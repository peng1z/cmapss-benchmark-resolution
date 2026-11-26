#!/usr/bin/env python3
"""Supplementary experiment (post hoc, outside the frozen design): competitive models.

Trains three deep RUL models that reach the accuracy range of recent C-MAPSS result tables and
writes per-engine official-test records in the same schema as code/run_analysis/records.jsonl,
so the same engine-level statistics can be applied.

Protocol (reference convention of the paper): 14 sensors, piecewise-linear target capped at 125,
window 30, last-window prediction per official test engine. Normalisation: global min-max on the
single-condition subsets (FD001, FD003); operating-condition-specific z-scores on the
multi-condition subsets (FD002, FD004), with the six regimes found by k-means on the three
operating settings of the training fleet. Every model is trained on all training engines with a
fixed budget (60 epochs, Adam, cosine learning-rate decay, gradient clipping); nothing is tuned on
the test set. Test engines shorter than the window are
front-padded with their first row, and the padding is recorded. The convolutional and attention
models train on the Apple GPU (MPS) when available, so repeated runs agree to floating-point
tolerance rather than bit for bit.

Usage: python run_competitive.py --data <dir> --out <records.jsonl> --subset FD001 [--seeds 0,1,2,3,4]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

SENSORS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
FEATS = [f"s{i}" for i in SENSORS]
COLS = ["unit", "cycle", "os1", "os2", "os3"] + [f"s{i}" for i in range(1, 22)]
CAP, W = 125, 30
MULTI_CONDITION = {"FD002", "FD004"}
EPOCHS, BATCH, LR = 60, 512, 1e-3
MODELS = ["cnn_li", "lstm", "transformer"]


def load(subset, data_dir):
    rd = lambda k: pd.read_csv(f"{data_dir}/{k}_{subset}.txt", sep=r"\s+", header=None, names=COLS)
    rul = pd.read_csv(f"{data_dir}/RUL_{subset}.txt", sep=r"\s+", header=None)[0].to_numpy(float)
    return rd("train"), rd("test"), rul


def normaliser(subset, train):
    """Return a function that maps a frame to normalised sensor values, fitted on training rows only."""
    if subset not in MULTI_CONDITION:
        lo, hi = train[FEATS].min().to_numpy(), train[FEATS].max().to_numpy()
        return lambda df: ((df[FEATS].to_numpy() - lo) / (hi - lo + 1e-12)).astype(np.float32)
    km = KMeans(n_clusters=6, n_init=10, random_state=0).fit(train[["os1", "os2", "os3"]].to_numpy())
    reg = km.predict(train[["os1", "os2", "os3"]].to_numpy())
    mu = np.stack([train[FEATS].to_numpy()[reg == k].mean(0) for k in range(6)])
    sd = np.stack([train[FEATS].to_numpy()[reg == k].std(0) for k in range(6)]) + 1e-6

    def f(df):
        r = km.predict(df[["os1", "os2", "os3"]].to_numpy())
        return ((df[FEATS].to_numpy() - mu[r]) / sd[r]).astype(np.float32)
    return f


def train_windows(train, norm, units):
    X, y = [], []
    for u in units:
        g = train[train.unit == u].sort_values("cycle")
        a = norm(g)
        T = len(a)
        for t in range(W, T + 1):
            X.append(a[t - W:t])
            y.append(min(T - t, CAP))
    return np.stack(X), np.asarray(y, np.float32)


def test_windows(test, norm):
    X, padded, units = [], [], sorted(test.unit.unique())
    for u in units:
        a = norm(test[test.unit == u].sort_values("cycle"))
        pad = len(a) < W
        if pad:
            a = np.vstack([np.repeat(a[:1], W - len(a), 0), a])
        X.append(a[-W:])
        padded.append(pad)
    return np.stack(X), padded, units


class CNNLi(nn.Module):
    """Li, Ding and Sun (2018): four 10x1 convolutions with 10 filters, a 3x1 convolution, dropout, FC 100."""
    def __init__(self, n_feat):
        super().__init__()
        c = lambda i, o, k: nn.Sequential(nn.ZeroPad2d((0, 0, (k - 1) // 2, k // 2)), nn.Conv2d(i, o, (k, 1)))
        self.conv = nn.Sequential(c(1, 10, 10), nn.Tanh(), c(10, 10, 10), nn.Tanh(), c(10, 10, 10), nn.Tanh(),
                                  c(10, 10, 10), nn.Tanh(), c(10, 1, 3), nn.Tanh())
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(W * n_feat, 100), nn.Tanh(), nn.Linear(100, 1))

    def forward(self, x):
        return self.head(self.conv(x[:, None]))


class LSTMNet(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1])


class TransformerNet(nn.Module):
    def __init__(self, n_feat, d=32):
        super().__init__()
        self.inp = nn.Linear(n_feat, d)
        self.pos = nn.Parameter(torch.zeros(1, W, d))
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.enc(self.inp(x) + self.pos).mean(1))


ARCH = {"cnn_li": CNNLi, "lstm": LSTMNet, "transformer": TransformerNet}


GPU = "mps" if torch.backends.mps.is_available() else "cpu"
# LSTM training on MPS (torch 2.8) did not converge in our checks (FD001 test RMSE 23-29 versus 14.7 on CPU
# with identical code), so the LSTM runs on the CPU and the convolutional and attention models on the GPU.
DEVICE_FOR = {"cnn_li": GPU, "lstm": "cpu", "transformer": GPU}


def predict(net, X):
    with torch.no_grad():
        return torch.cat([net(X[i:i + 4096]) for i in range(0, len(X), 4096)])


def fit_predict(model_name, Xtr, ytr, Xte, seed):
    """Fixed budget, no test-set or validation-set tuning: Adam with cosine decay, gradient clipping."""
    dev = DEVICE_FOR[model_name]
    torch.manual_seed(seed)
    net = ARCH[model_name](Xtr.shape[2]).to(dev)
    opt = torch.optim.Adam(net.parameters(), LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    # Targets are trained on the unit scale (RUL / 125) and mapped back to cycles for prediction.
    xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(ytr / CAP, device=dev)[:, None]
    gen = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(xt), generator=gen).to(dev)
        for i in range(0, len(xt), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            ((net(xt[idx]) - yt[idx]) ** 2).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
    net.eval()
    return predict(net, torch.tensor(Xte, device=dev)).squeeze(1).cpu().numpy().astype(float) * CAP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    seeds = [int(s) for s in a.seeds.split(",")]
    train, test, rul = load(a.subset, a.data)
    norm = normaliser(a.subset, train)
    Xte, padded, units = test_windows(test, norm)
    if len(units) != len(rul):
        raise SystemExit(f"{a.subset}: {len(units)} test engines but {len(rul)} RUL rows")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Xtr, ytr = train_windows(train, norm, sorted(train.unit.unique()))
    for seed in seeds:
        for m in MODELS:
            t0 = time.time()
            pred = fit_predict(m, Xtr, ytr, Xte, seed)
            with open(out, "a") as f:
                for u, p, y, pad in zip(units, pred, rul, padded):
                    e = float(p) - float(y)
                    f.write(json.dumps({"subset": a.subset, "arm": "competitive", "split": "official", "eval": "official",
                                        "probe": m, "method": m, "seed": seed, "engine": int(u), "window": "last",
                                        "padded": bool(pad), "y_true": float(y), "y_pred": float(p), "err": e,
                                        "sq_err": e * e, "abs_err": abs(e),
                                        "score": float(np.exp(-e / 13) - 1 if e < 0 else np.exp(e / 10) - 1)}) + "\n")
            rmse = float(np.sqrt(np.mean((pred - rul) ** 2)))
            print(json.dumps({"subset": a.subset, "model": m, "seed": seed, "test_rmse": round(rmse, 3),
                              "epochs": EPOCHS, "padded": int(sum(padded)),
                              "seconds": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()
