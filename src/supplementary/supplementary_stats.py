#!/usr/bin/env python3
"""Supplementary engine-level statistics (post hoc, outside the frozen design).

S1  Competitive model set: the paper's statistics (leave-one-engine-out flip rate, adjacent-pair
    interval half width, A/A seed twins) recomputed on the three competitive models.
S2  Gap versus reversal: for every pair of models in the same subset, arm and seed, the paired
    RMSE gap on the official test set and the engine-bootstrap probability that the order reverses.
S3  Interval calibration: an exchangeable null built by swapping two models' predictions within
    each engine at random (the population difference is zero by symmetry); the share of 95%
    engine-bootstrap intervals that cover zero should be close to 0.95.

All resampling is over test engines with a fixed generator. Seeds of a stochastic model are
correlated rows of the same engine. Deterministic probes (ridge, knn) are reused at every seed.

Usage: python supplementary_stats.py --probes <official_probe_records.jsonl>
                                     --competitive <records_competitive.jsonl> --out <dir>
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

B = 2000
N_SWAP = 200
B_SWAP = 1000
SEEDS = [0, 1, 2, 3, 4]


def load(path):
    df = pd.read_json(path, lines=True)
    df = df[(df["split"] == "official") & (df["eval"] == "official")]
    if df.duplicated(["subset", "arm", "probe", "seed", "engine"]).any():
        raise SystemExit(f"duplicate records in {path}")
    return df


def sq_matrix(g, models, seed):
    """engines x models squared-error matrix for one seed (deterministic models reuse their single fit)."""
    cols = []
    for m in models:
        gm = g[g.probe == m]
        gs = gm[gm.seed == seed] if gm.seed.nunique() > 1 else gm
        cols.append(gs.sort_values("engine").sq_err.to_numpy(float))
    lens = {len(c) for c in cols}
    if len(lens) != 1:
        raise SystemExit("models have different engine counts")
    return np.column_stack(cols)


def rmse_boot(E, idx):
    """RMSE of every model on every bootstrap resample: (B, models)."""
    return np.sqrt(E[idx].mean(axis=1))


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def flip_indicators(E):
    """Per-engine indicator that leaving the engine out changes the RMSE order of the models."""
    n = len(E)
    total = E.sum(0)
    full = np.argsort(np.sqrt(total / n), kind="stable")
    loo = np.sqrt((total[None, :] - E) / (n - 1))
    return np.array([not np.array_equal(np.argsort(loo[i], kind="stable"), full) for i in range(n)], float)


def s1_competitive(comp, rng):
    out = {}
    for subset, g in comp.groupby("subset"):
        models = sorted(g.probe.unique())
        seeds = sorted(g.seed.unique())
        n = g.engine.nunique()
        idx = rng.integers(0, n, size=(B, n))
        rmse_by_seed, flips, half_widths, pairs = {}, [], [], []
        for s in seeds:
            E = sq_matrix(g, models, s)
            r = np.sqrt(E.mean(0))
            rmse_by_seed[int(s)] = dict(zip(models, map(float, r)))
            flips.append(flip_indicators(E))
            order = np.argsort(r)
            rb = rmse_boot(E, idx)
            hw = []
            for a, b in zip(order[:-1], order[1:]):
                d = rb[:, a] - rb[:, b]
                c = ci(d)
                hw.append((c[1] - c[0]) / 2)
                pairs.append({"seed": int(s), "pair": f"{models[a]}-{models[b]}", "diff": float(r[a] - r[b]), "ci": c})
            half_widths.append(float(np.median(hw)))
        F = np.column_stack(flips)                       # engines x seeds
        boot_rate = F[idx].mean(axis=(1, 2))
        nc1 = {}
        for j, m in enumerate(models):
            e0, e1 = sq_matrix(g, models, seeds[0])[:, j], sq_matrix(g, models, seeds[1])[:, j]
            d = np.sqrt(e0[idx].mean(1)) - np.sqrt(e1[idx].mean(1))
            c = ci(d)
            nc1[m] = {"diff": float(np.sqrt(e0.mean()) - np.sqrt(e1.mean())), "ci": c, "covers_zero": bool(c[0] <= 0 <= c[1])}
        rm = pd.DataFrame(rmse_by_seed).T
        out[subset] = {
            "n_engines": int(n), "models": models,
            "rmse_mean": rm.mean().round(3).to_dict(), "rmse_min": rm.min().round(3).to_dict(), "rmse_max": rm.max().round(3).to_dict(),
            "flip_rate": float(F.mean()), "flip_rate_ci": ci(boot_rate),
            "half_width_by_seed": half_widths, "half_width_median": float(np.median(half_widths)),
            "adjacent_pairs": pairs, "nc1_seed0_vs_seed1": nc1,
            "padded_test_engines": int(g[(g.probe == models[0]) & (g.seed == seeds[0])].padded.sum()),
        }
    return out


def pair_rows(df, label, rng):
    rows = []
    for (subset, arm), g in df.groupby(["subset", "arm"]):
        models = sorted(g.probe.unique())
        n = g.engine.nunique()
        idx = rng.integers(0, n, size=(B, n))
        for s in SEEDS:
            if s not in set(g.seed):
                continue
            E = sq_matrix(g, models, s)
            r = np.sqrt(E.mean(0))
            rb = rmse_boot(E, idx)
            for a, b in itertools.combinations(range(len(models)), 2):
                d = rb[:, a] - rb[:, b]
                gap = r[a] - r[b]
                c = ci(d)
                rows.append({"set": label, "subset": subset, "arm": arm, "seed": s, "n_engines": n,
                             "pair": f"{models[a]}-{models[b]}", "abs_gap": abs(float(gap)),
                             "p_reversal": float(np.mean(np.sign(d) != np.sign(gap))),
                             "half_width": (c[1] - c[0]) / 2, "boot_sd": float(np.std(d))})
    return pd.DataFrame(rows)


def s2_summary(pairs):
    summ = {}
    for (st, subset), g in pairs.groupby(["set", "subset"]):
        ref = g[g.arm.isin(["a0_ref", "competitive"])]
        resolved = g[g.p_reversal < 0.025]
        summ[f"{st}|{subset}"] = {
            "n_pairs": int(len(g)),
            "median_half_width_reference": float(ref.half_width.median()),
            "share_pairs_gap_below_1_cycle_with_p_reversal_above_0.05": float(
                (g[g.abs_gap < 1].p_reversal > 0.05).mean()) if (g.abs_gap < 1).any() else None,
            "smallest_gap_with_p_reversal_below_0.025": float(resolved.abs_gap.min()) if len(resolved) else None,
            "largest_gap_with_p_reversal_above_0.025": float(g[g.p_reversal >= 0.025].abs_gap.max()) if (g.p_reversal >= 0.025).any() else None,
        }
    return summ


def s3_calibration(df, label, rng):
    res = {}
    for subset, g in df[df.arm.isin(["a0_ref", "competitive"])].groupby("subset"):
        models = sorted(g.probe.unique())
        E = sq_matrix(g, models, 0)
        n = len(E)
        order = np.argsort(np.sqrt(E.mean(0)))
        covered = []
        for a, b in zip(order[:-1], order[1:]):
            for _ in range(N_SWAP):
                swap = rng.random(n) < 0.5
                x = np.where(swap, E[:, b], E[:, a])
                y = np.where(swap, E[:, a], E[:, b])
                idx = rng.integers(0, n, size=(B_SWAP, n))
                d = np.sqrt(x[idx].mean(1)) - np.sqrt(y[idx].mean(1))
                lo, hi = np.percentile(d, [2.5, 97.5])
                covered.append(lo <= 0 <= hi)
        cov = np.array(covered, float)
        res[subset] = {"coverage": float(cov.mean()),
                       "binomial_se": float(np.sqrt(cov.mean() * (1 - cov.mean()) / len(cov))),
                       "n_null_pairs": int(len(cov))}
    return {label: res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True)
    ap.add_argument("--competitive", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    probes, comp = load(a.probes), load(a.competitive)
    results = {"S1_competitive": s1_competitive(comp, rng)}
    pairs = pd.concat([pair_rows(probes, "probes", rng), pair_rows(comp, "competitive", rng)], ignore_index=True)
    pairs.to_csv(out / "gap_reversal_pairs.csv", index=False)
    results["S2_gap_reversal"] = s2_summary(pairs)
    results["S3_calibration"] = {**s3_calibration(probes, "probes", rng), **s3_calibration(comp, "competitive", rng)}
    (out / "supplementary_results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({k: v for k, v in results.items() if k != "S1_competitive"}, indent=1))
    for s, v in results["S1_competitive"].items():
        print(s, v["rmse_mean"], "flip", round(v["flip_rate"], 3), v["flip_rate_ci"], "hw", round(v["half_width_median"], 2),
              {m: (round(x["diff"], 2), x["covers_zero"]) for m, x in v["nc1_seed0_vs_seed1"].items()}, "padded", v["padded_test_engines"])


if __name__ == "__main__":
    main()
