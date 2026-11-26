#!/usr/bin/env python3
"""Figure 5 (post hoc): engine-bootstrap reversal probability against the observed paired RMSE gap.

Reads gap_reversal_pairs.csv written by experiments/analysis/supplementary_stats.py and uses the
same IJPHM figure style as make_figures.py. Prints the reference-convention summary quoted in the text.

Usage: python make_fig_gap_reversal.py <gap_reversal_pairs.csv> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from make_figures import COL_W, GREY, plt, save

REFERENCE_ARMS = ("a0_ref", "competitive")
RESOLVED = 0.025          # two-sided 95% interval excludes zero
X_MAX = 6.0


def summary(ref: pd.DataFrame) -> None:
    for st, g in ref.groupby("set"):
        small = g[g.abs_gap < 1]
        print(f"{st}: {len(g)} pairs; gap<1: {len(small)}, unresolved share {np.mean(small.p_reversal >= RESOLVED):.3f}; "
              f"smallest resolved gap {g[g.p_reversal < RESOLVED].abs_gap.min():.2f}; "
              f"largest unresolved gap {g[g.p_reversal >= RESOLVED].abs_gap.max():.2f}")
        for lo, hi in [(0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 99)]:
            b = g[(g.abs_gap >= lo) & (g.abs_gap < hi)]
            if len(b):
                print(f"   gap [{lo},{hi}): n={len(b)}, resolved share {np.mean(b.p_reversal < RESOLVED):.2f}, "
                      f"median p_rev {b.p_reversal.median():.3f}")


def main() -> None:
    pairs, out = pd.read_csv(sys.argv[1]), Path(sys.argv[2])
    ref = pairs[pairs.arm.isin(REFERENCE_ARMS)]
    summary(ref)
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    style = {"probes": dict(marker="o", facecolors="none", edgecolors="0.0", s=10, linewidths=0.5,
                            label="Probe pairs (reference convention)"),
             "competitive": dict(marker="^", color=GREY, s=12, linewidths=0,
                                 label="Competitive-model pairs")}
    for st in ("probes", "competitive"):
        g = ref[(ref.set == st) & (ref.abs_gap <= X_MAX)]
        ax.scatter(g.abs_gap, g.p_reversal, **style[st])
    ax.axhline(RESOLVED, ls="--", color="0.0", lw=0.6)
    ax.axvline(1.0, ls=":", color="0.0", lw=0.6)
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(-0.01, 0.52)
    ax.set_xlabel("Observed paired RMSE gap (cycles)")
    ax.set_ylabel("Engine-bootstrap reversal probability")
    ax.legend(frameon=False, loc="upper right")
    save(fig, out, "fig5_gap_reversal")


if __name__ == "__main__":
    main()
