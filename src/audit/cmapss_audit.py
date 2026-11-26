#!/usr/bin/env python3
"""cmapss_audit.py: engine-level records for the C-MAPSS benchmark-resolution audit.

Runs inside the isolated CPU container only. Reads /data (C-MAPSS text files, read-only),
writes per-engine prediction records to /out. Every stochastic step is seeded; no set
iteration order affects any output (all iteration is over sorted lists / numpy arrays).

Modes:
  pilot   FD001, reference arm, all probes, seeds 0..2, official test only
  full    all subsets, all arms, all probes, 5 seeds, official test + engine-disjoint holdouts
"""
import argparse, json, os, sys, time, hashlib
import numpy as np, pandas as pd

SENSORS = [2,3,4,7,8,9,11,12,13,14,15,17,20,21]          # Li, Ding, Sun 2018 selection
COLS = ["unit","cycle","os1","os2","os3"] + [f"s{i}" for i in range(1,22)]
CAP = 125
PROBES = ["ridge","knn","rf","hgb","mlp","cnn"]
STOCHASTIC = {"rf","hgb","mlp","cnn"}

def sha(p):
    h=hashlib.sha256(); h.update(open(p,"rb").read()); return h.hexdigest()

def load(subset, data_dir):
    tr = pd.read_csv(f"{data_dir}/train_{subset}.txt", sep=r"\s+", header=None, names=COLS)
    te = pd.read_csv(f"{data_dir}/test_{subset}.txt",  sep=r"\s+", header=None, names=COLS)
    rul = pd.read_csv(f"{data_dir}/RUL_{subset}.txt", sep=r"\s+", header=None)[0].to_numpy()
    tr["unit"]=tr["unit"].astype(int); te["unit"]=te["unit"].astype(int)
    return tr, te, rul

def windows_train(df, units, W, cap, feats, lo, hi):
    X, y, uid = [], [], []
    for u in sorted(units):
        g = df[df.unit==u].sort_values("cycle")
        a = ((g[feats].to_numpy()-lo)/(hi-lo+1e-12)).astype(np.float32)
        T = len(a); maxc = T
        for t in range(W, T+1):
            X.append(a[t-W:t]); r = maxc - t; y.append(min(r, cap) if cap else r); uid.append(u)
    return np.stack(X), np.asarray(y, np.float32), np.asarray(uid)

def last_window(g, W, feats, lo, hi):
    a = ((g.sort_values("cycle")[feats].to_numpy()-lo)/(hi-lo+1e-12)).astype(np.float32)
    # The flag must be computed before padding: after padding len(a) == W, so testing it
    # afterwards always returned False (records written before this fix carry padded=False).
    padded = len(a) < W
    if padded: a = np.vstack([np.repeat(a[:1], W-len(a), 0), a])   # front-pad short engines with the first row
    return a[-W:], padded

def fit_predict(probe, Xtr, ytr, Xte, seed):
    n, W, F = Xtr.shape; Xf = Xtr.reshape(n, W*F); Xtf = Xte.reshape(len(Xte), W*F)
    if probe=="ridge":
        from sklearn.linear_model import Ridge; m=Ridge(alpha=1.0).fit(Xf,ytr); return m.predict(Xtf)
    if probe=="knn":
        from sklearn.neighbors import KNeighborsRegressor; m=KNeighborsRegressor(n_neighbors=10).fit(Xf,ytr); return m.predict(Xtf)
    if probe=="rf":
        from sklearn.ensemble import RandomForestRegressor
        m=RandomForestRegressor(n_estimators=100, max_features=0.3, min_samples_leaf=5, n_jobs=4, random_state=seed).fit(Xf,ytr); return m.predict(Xtf)
    if probe=="hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        m=HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed).fit(Xf,ytr); return m.predict(Xtf)
    if probe=="mlp":
        from sklearn.neural_network import MLPRegressor
        m=MLPRegressor(hidden_layer_sizes=(64,), max_iter=200, early_stopping=True, random_state=seed).fit(Xf,ytr); return m.predict(Xtf)
    if probe=="cnn":
        import torch, torch.nn as nn
        torch.manual_seed(seed); torch.set_num_threads(4)
        net = nn.Sequential(nn.Conv1d(F,16,5,padding=2), nn.ReLU(), nn.Conv1d(16,16,5,padding=2), nn.ReLU(),
                            nn.Flatten(), nn.Linear(16*W,64), nn.ReLU(), nn.Linear(64,1))   # Li et al. 2018 style: flatten, no pooling
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        xt = torch.tensor(Xtr).permute(0,2,1); yt = torch.tensor(ytr)[:,None]
        g = torch.Generator().manual_seed(seed)
        for ep in range(25):
            perm = torch.randperm(len(xt), generator=g)
            for i in range(0, len(xt), 256):
                idx = perm[i:i+256]; opt.zero_grad(); loss = ((net(xt[idx])-yt[idx])**2).mean(); loss.backward(); opt.step()
        with torch.no_grad(): return net(torch.tensor(Xte).permute(0,2,1)).squeeze(1).numpy()
    raise ValueError(probe)

def run_arm(subset, arm, tr, te, rul, seeds, probes, out, split_id="official", train_units=None, eval_mode="official", rng=None):
    W = arm["window"]; cap = arm["cap"]; feats=[f"s{i}" for i in SENSORS]
    units = sorted(tr.unit.unique()) if train_units is None else sorted(train_units)
    trsub = tr[tr.unit.isin(units)]
    lo = trsub[feats].min().to_numpy(); hi = trsub[feats].max().to_numpy()     # normalisation fitted on training engines only
    Xtr, ytr, _ = windows_train(tr, units, W, cap, feats, lo, hi)
    # evaluation set
    if eval_mode=="official":
        ev = []; 
        for k,u in enumerate(sorted(te.unit.unique())):
            x, padded = last_window(te[te.unit==u], W, feats, lo, hi); ev.append((u, x, float(rul[k]), padded, "last"))
        Xte = np.stack([e[1] for e in ev])
    else:  # holdout engines from the training fleet
        ev = []
        for u in sorted(eval_units := [u for u in tr.unit.unique() if u not in set(units)]):
            g = tr[tr.unit==u].sort_values("cycle"); T=len(g)
            if eval_mode=="holdout_last":      # seeded random truncation, RUL >= 1, at least W cycles observed
                t = int(rng.integers(W, T)) if T>W else T; r = T-t
                x,_ = last_window(g.iloc[:t], W, feats, lo, hi); ev.append((u,x,float(r),False,"last"))
            else:                             # all windows
                a=((g[feats].to_numpy()-lo)/(hi-lo+1e-12)).astype(np.float32)
                for t in range(W, T+1): ev.append((u, a[t-W:t], float(T-t), False, f"w{t}"))
        Xte = np.stack([e[1] for e in ev])
    for probe in probes:
        for seed in (seeds if probe in STOCHASTIC else [seeds[0]]):
            t0=time.time(); pred = fit_predict(probe, Xtr, ytr, Xte, seed)
            with open(out, "a") as f:
                for (u,_,ytrue,padded,widx), p in zip(ev, pred):
                    e = float(p)-ytrue
                    f.write(json.dumps({"subset":subset,"arm":arm["name"],"split":split_id,"eval":eval_mode,"probe":probe,"method":probe,"seed":seed,
                                        "engine":int(u),"window":widx,"padded":bool(padded),"y_true":ytrue,"y_pred":float(p),
                                        "err":e,"sq_err":e*e,"abs_err":abs(e),
                                        "score":float(np.exp(-e/13)-1 if e<0 else np.exp(e/10)-1)})+"\n")
            print(f"{subset} {arm['name']} {split_id} {eval_mode} {probe} seed={seed} n_train_win={len(Xtr)} n_eval={len(ev)} rmse={np.sqrt(np.mean((pred-np.array([e[2] for e in ev]))**2)):.2f} t={time.time()-t0:.0f}s", flush=True)

ARMS = {"a0_ref":{"name":"a0_ref","window":30,"cap":CAP}, "a1_nocap":{"name":"a1_nocap","window":30,"cap":0},
        "a2_w15":{"name":"a2_w15","window":15,"cap":CAP}, "a3_w50":{"name":"a3_w50","window":50,"cap":CAP}}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=["pilot","full"],required=True)
    ap.add_argument("--data",default="/data"); ap.add_argument("--out",default="/out"); ap.add_argument("--subsets",default=None,help="comma list, e.g. FD001,FD003"); a=ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    manifest={"script_sha256":sha(__file__),"mode":a.mode,"started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
              "env":{"python":sys.version.split()[0],"PYTHONHASHSEED":os.environ.get("PYTHONHASHSEED"),"image_digest":os.environ.get("HERMES_IMAGE_DIGEST")},
              "inputs":{}}
    import sklearn, torch; manifest["env"].update({"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__,"torch":torch.__version__})
    subsets = ["FD001"] if a.mode=="pilot" else (a.subsets.split(",") if a.subsets else ["FD001","FD002","FD003","FD004"])
    tag = "_"+"_".join(subsets) if a.subsets else ""
    seeds = [0,1,2] if a.mode=="pilot" else [0,1,2,3,4]
    rec = f"{a.out}/records{tag}.jsonl"
    if os.path.exists(rec): os.unlink(rec)
    for s in subsets:
        for kind in ("train","test","RUL"): manifest["inputs"][f"{kind}_{s}.txt"]=sha(f"{a.data}/{kind}_{s}.txt")
        tr,te,rul = load(s, a.data)
        manifest.setdefault("counts",{})[s]={"train_engines":int(tr.unit.nunique()),"test_engines":int(te.unit.nunique()),"rul_rows":int(len(rul))}
        arms = ["a0_ref"] if a.mode=="pilot" else list(ARMS)
        for an in arms:
            run_arm(s, ARMS[an], tr, te, rul, seeds, PROBES, rec)
        if a.mode=="full":
            rng = np.random.default_rng(1000)
            units = sorted(tr.unit.unique()); n_hold = max(1, int(round(0.2*len(units))))
            for r in range(20):
                hold = sorted(rng.choice(units, n_hold, replace=False).tolist()); train_units=[u for u in units if u not in set(hold)]
                # deviation D1 (recorded in deviations.json): holdout arms reduced to a0_ref x 1 seed for compute feasibility
                for an in ("a0_ref",):
                    run_arm(s, ARMS[an], tr, te, rul, seeds[:1], PROBES, rec, split_id=f"split{r:02d}", train_units=train_units, eval_mode="holdout_last", rng=np.random.default_rng(2000+r))
                run_arm(s, ARMS["a0_ref"], tr, te, rul, seeds[:1], PROBES, rec, split_id=f"split{r:02d}", train_units=train_units, eval_mode="holdout_all", rng=np.random.default_rng(3000+r))
    manifest["finished_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()); manifest["records_sha256"]=sha(rec)
    json.dump(manifest, open(f"{a.out}/run_manifest{tag}.json","w"), indent=1)
if __name__=="__main__": main()
