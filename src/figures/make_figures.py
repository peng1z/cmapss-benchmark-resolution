#!/usr/bin/env python3
"""Redraw the four manuscript figures to the IJPHM figure rules (template, "Figure Styles"):
grayscale, series distinguished by marker and line shape rather than colour, no background
fill, clear legend, fonts sized to match 10 pt text at final print size, vector PDF output.

Data are read unchanged from the frozen analysis outputs; only the styling differs from
code/figures.py in the submission package.

Usage: python make_figures.py <analysis_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
ARMS = ["a0_ref", "a1_nocap", "a2_w15", "a3_w50"]
ARM_LABELS = ["cap125, w30\n(reference)", "no cap", "w15", "w50"]
COL_W = 3.38    # IJPHM single-column width (inches)
PAGE_W = 7.0    # IJPHM two-column text width (inches)
BLACK, GREY, LIGHT = "0.0", "0.45", "0.85"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",  # Times-compatible glyphs for minus, Delta, tau and plus-minus
    "axes.unicode_minus": True,
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "lines.linewidth": 0.8,
    "errorbar.capsize": 2,
    "pdf.fonttype": 42,     # embed TrueType fonts
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
})


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def fig_flip_rates(ev: dict, out: Path) -> None:
    rows = []
    for k, v in ev["arms"].items():
        s, arm, met = k.split("|")
        rows.append({"subset": s, "arm": arm, "metric": met, "est": v["estimate"],
                     "lo": v["ci_low"], "hi": v["ci_high"], "n": v["n_units"]})
    df = pd.DataFrame(rows)
    styles = {"rmse": dict(fmt="o", color=BLACK, mfc=BLACK, label="RMSE ranking"),
              "score": dict(fmt="^", color=GREY, mfc="white", label="PHM08 score ranking")}
    fig, axes = plt.subplots(1, 4, figsize=(PAGE_W, 2.3), sharey=True)
    for ax, s in zip(axes, SUBSETS):
        d = df[df.subset == s]
        for met, off in (("rmse", -0.15), ("score", 0.15)):
            dd = d[d.metric == met].set_index("arm").reindex(ARMS)
            x = np.arange(len(ARMS)) + off
            ax.errorbar(x, dd.est, yerr=[dd.est - dd.lo, dd.hi - dd.est], ms=3.5, mew=0.7, **styles[met])
        ax.axhline(0.05, ls="--", color=BLACK, lw=0.6)
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels(ARM_LABELS, rotation=35, ha="right")
        ax.set_title(f"{s} ({int(d.n.iloc[0])} test engines)")
    axes[0].set_ylabel("Leave-one-engine-out flip rate")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], ls="--", color=BLACK, lw=0.6))
    labels.append("Frozen margin 0.05")
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig1_flip_rates")


def fig_adjacent_pairs(analysis: Path, out: Path) -> None:
    t = pd.read_csv(analysis / "table_adjacent_pairs.csv")
    t0 = t[(t.arm == "a0_ref") & (t.seed == t.seed.min())]
    fig, axes = plt.subplots(1, 4, figsize=(PAGE_W, 2.2), gridspec_kw={"wspace": 0.75})
    for ax, s in zip(axes, SUBSETS):
        d = t0[t0.subset == s].reset_index(drop=True)
        ax.axvspan(-1, 1, color=LIGHT, lw=0, label=r"$\pm$1 cycle")
        ax.axvline(0, color=BLACK, lw=0.5)
        ax.errorbar(d["diff"], range(len(d)), xerr=[d["diff"] - d.ci_low, d.ci_high - d["diff"]],
                    fmt="s", ms=3, color=BLACK, label="Paired difference, 95% CI")
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([p.replace("-", " vs ") for p in d.pair])
        ax.set_title(s)
        ax.set_xlabel(r"Paired $\Delta$RMSE (cycles)")
        lo, hi = min(d.ci_low.min(), -1.5), max(d.ci_high.max(), 1.5)
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.1))
    save(fig, out, "fig2_adjacent_pairs")


def fig_mrd_vs_n(res: dict, out: Path) -> None:
    markers = {"FD001": "o", "FD002": "s", "FD003": "^", "FD004": "D"}
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    for s in SUBSETS:
        for arm in ARMS:
            e = res["E1_mrd"].get(f"{s}|{arm}")
            if not e:
                continue
            ref = arm == "a0_ref"
            ax.scatter(e["n_engines"], e["median_half_width"], marker=markers[s], s=26 if ref else 18,
                       facecolor=BLACK if ref else "white", edgecolor=BLACK, linewidths=0.7)
    ax.axhline(1.0, ls="--", color=BLACK, lw=0.6)
    ax.set_xlabel("Number of official test engines")
    ax.set_ylabel("Median CI half width (cycles)")
    handles = [Line2D([], [], marker=markers[s], ls="", color=BLACK, mfc="white", label=s) for s in SUBSETS]
    handles += [Line2D([], [], marker="o", ls="", color=BLACK, mfc=BLACK, label="Reference convention (filled)"),
                Line2D([], [], marker="o", ls="", color=BLACK, mfc="white", label="Alternative arms (open)"),
                Line2D([], [], ls="--", color=BLACK, lw=0.6, label="One cycle")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False, ncol=2,
              columnspacing=0.8, handletextpad=0.3)
    ax.set_ylim(0.5, 6.3)
    save(fig, out, "fig3_mrd_vs_n")


def fig_tau(res: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    for i, s in enumerate(SUBSETS):
        e = res["E2_tau_resample"].get(f"{s}|a0_ref")
        if e:
            for key, off, fmt, mfc, lab in (("tau_rmse_by_seed", -0.2, "o", BLACK, "Engine resample, RMSE (exploratory)"),
                                            ("tau_score_by_seed", 0.0, "^", "white", "Engine resample, score (exploratory)")):
                m = np.mean([t[0] for t in e[key]])
                lo = np.mean([t[1][0] for t in e[key]])
                hi = np.mean([t[1][1] for t in e[key]])
                ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], fmt=fmt, ms=3.5, color=BLACK, mfc=mfc,
                            mew=0.7, label=lab if i == 0 else None)
        c = res["E4_cross_split"].get(f"{s}|a0_ref|holdout_last")
        if c:
            ax.errorbar(i + 0.2, c["tau_mean"], yerr=[[c["tau_mean"] - c["ci_across_splits"][0]],
                                                     [c["ci_across_splits"][1] - c["tau_mean"]]],
                        fmt="s", ms=3.5, color=GREY, mfc=GREY, ls="none",
                        label="Engine-disjoint holdout, RMSE (frozen)" if i == 0 else None)
    ax.axhline(0.8, ls="--", color=BLACK, lw=0.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(SUBSETS)
    ax.set_ylabel(r"Kendall $\tau$ with official ranking")
    ax.set_ylim(-0.25, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, ncol=1)
    save(fig, out, "fig4_tau")


def main() -> None:
    analysis, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((analysis / "analysis_results.json").read_text())
    ev = json.loads((analysis / "evaluation_report.json").read_text())
    fig_flip_rates(ev, out)
    fig_adjacent_pairs(analysis, out)
    fig_mrd_vs_n(res, out)
    fig_tau(res, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
