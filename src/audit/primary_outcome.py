#!/usr/bin/env python3
"""Primary outcome: leave-one-engine-out ranking flip rate with engine cluster bootstrap intervals.

Standalone reimplementation of the evaluation harness that produced results/primary/evaluation_report.json
(the harness itself belonged to the research pipeline and is not part of this repository). Input is
harness_records.jsonl, one row per (subset, arm, metric, seed, engine) with the 0/1 flip indicator.
The cluster is the engine: each bootstrap resample draws engines with replacement and keeps all of
their seed rows. Point estimates match the harness exactly; interval endpoints agree to Monte Carlo
error because the harness's random stream is not reproduced.

Usage: python primary_outcome.py --records harness_records.jsonl [--compare evaluation_report.json]
"""
import argparse
import json

import numpy as np
import pandas as pd

N_BOOT, CI_LEVEL, SEED = 2000, 0.95, 0


def cluster_bootstrap(g: pd.DataFrame, rng: np.random.Generator) -> dict:
    per_engine = g.groupby("engine").flip.agg(["sum", "count"])
    s, c = per_engine["sum"].to_numpy(float), per_engine["count"].to_numpy(float)
    idx = rng.integers(0, len(s), size=(N_BOOT, len(s)))
    boot = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(boot, [100 * (1 - CI_LEVEL) / 2, 100 * (1 + CI_LEVEL) / 2])
    return {"estimate": float(s.sum() / c.sum()), "ci_low": float(lo), "ci_high": float(hi),
            "n_units": int(len(s)), "n_rows": int(c.sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--compare", help="evaluation_report.json to compare against")
    a = ap.parse_args()
    df = pd.read_json(a.records, lines=True)
    if df.duplicated(["method", "seed", "engine"]).any():
        raise SystemExit("duplicate (method, seed, engine) rows in records")
    rng = np.random.default_rng(SEED)
    res = {m: cluster_bootstrap(g, rng) for m, g in sorted(df.groupby("method"))}
    ref = json.load(open(a.compare))["arms"] if a.compare else {}
    worst = 0.0
    for m, r in res.items():
        line = f"{m:24s} {r['estimate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
        if m in ref:
            d = max(abs(r["ci_low"] - ref[m]["ci_low"]), abs(r["ci_high"] - ref[m]["ci_high"]))
            if abs(r["estimate"] - ref[m]["estimate"]) > 1e-12:
                raise SystemExit(f"{m}: estimate {r['estimate']} differs from report {ref[m]['estimate']}")
            worst = max(worst, d)
            line += f"   report [{ref[m]['ci_low']:.3f}, {ref[m]['ci_high']:.3f}]"
        print(line)
    if ref:
        print(f"all estimates identical to the report; largest interval endpoint difference {worst:.4f}")


if __name__ == "__main__":
    main()
