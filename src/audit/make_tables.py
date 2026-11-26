#!/usr/bin/env python3
"""make_tables.py: emit manuscript Markdown tables, numbers.json and results.json (the correspondence
aggregate) straight from the logged analysis outputs. Every table row has a unique first-column label
and every numeric cell is a bare number, so results_correspondence.py can check each cell."""
import argparse, json
import pandas as pd, numpy as np
ap=argparse.ArgumentParser(); ap.add_argument("--payload",required=True); ap.add_argument("--out",required=True); a=ap.parse_args()
P=a.payload; R=json.load(open(f"{P}/analysis_results.json")); EV=json.load(open(f"{P}/evaluation_report.json"))
subsets=["FD001","FD002","FD003","FD004"]; arms=["a0_ref","a1_nocap","a2_w15","a3_w50"]
armname={"a0_ref":"cap125 w30","a1_nocap":"nocap","a2_w15":"w15","a3_w50":"w50"}
AGG={}; md=[]
def put(row,**kv):
    AGG.setdefault(row,{}).update({k:(float(v) if v is not None else None) for k,v in kv.items()})
r3=lambda x: f"{x:.3f}"; r2=lambda x: f"{x:.2f}"
md.append("Table 1. Primary outcome: leave one engine out ranking flip rate by subset, protocol arm and metric convention, with 95 percent engine cluster bootstrap intervals (2000 resamples, five seeds as correlated rows). Registered margin 0.05; cap125 w30 is the reference convention.\n")
md.append("| Cell | Test engines | RMSE flip rate | RMSE CI low | RMSE CI high | Score flip rate | Score CI low | Score CI high |\n|---|---|---|---|---|---|---|---|")
for s in subsets:
    for arm in arms:
        r=EV["arms"].get(f"{s}|{arm}|rmse"); c=EV["arms"].get(f"{s}|{arm}|score")
        if not r: continue
        lab=f"{s} {armname[arm]}"
        put(lab, test_engines=r["n_units"], rmse_flip_rate=round(r["estimate"],3), rmse_ci_low=round(r["ci_low"],3), rmse_ci_high=round(r["ci_high"],3), score_flip_rate=round(c["estimate"],3), score_ci_low=round(c["ci_low"],3), score_ci_high=round(c["ci_high"],3))
        md.append(f"| {lab} | {r['n_units']} | {r3(r['estimate'])} | {r3(r['ci_low'])} | {r3(r['ci_high'])} | {r3(c['estimate'])} | {r3(c['ci_low'])} | {r3(c['ci_high'])} |")
md.append("\nTable 2. Operating point of the six probes on the official test set under the reference convention (seed 0): RMSE in cycles, PHM08 score, and rank position under each convention. Row labels give the subset and the probe.\n")
md.append("| Cell | RMSE | Score | Rank RMSE | Rank score |\n|---|---|---|---|---|")
for s in subsets:
    o=R["official"].get(f"{s}|a0_ref|seed0")
    for p in o["order_rmse"]:
        lab=f"{s} {p}"; put(lab, rmse=round(o["rmse"][p],2), score=round(o["score"][p],0), rank_rmse=o["order_rmse"].index(p)+1, rank_score=o["order_score"].index(p)+1)
        md.append(f"| {lab} | {o['rmse'][p]:.2f} | {o['score'][p]:.0f} | {o['order_rmse'].index(p)+1} | {o['order_score'].index(p)+1} |")
md.append("\nTable 3. Secondary estimands under the reference convention: adjacent pair uncertainty half width (median over seeds of the engine bootstrap interval half width of adjacent pair RMSE differences, cycles), Kendall tau between the official ranking and engine resampled rankings (mean over seeds, with mean interval endpoints), top 1 retention, RMSE versus score top 1 swap probability, and tau against 20 engine disjoint holdouts with a percentile interval across splits. The resample and swap columns are exploratory.\n")
md.append("| Cell | Uncertainty half width | Tau resample RMSE | Tau resample RMSE low | Tau resample RMSE high | Tau resample score | Top 1 retention RMSE | Top 1 swap RMSE vs score | Tau holdout | Tau holdout low | Tau holdout high |\n|---|---|---|---|---|---|---|---|---|---|---|")
for s in subsets:
    e=R["E1_mrd"][f"{s}|a0_ref"]; t=R["E2_tau_resample"][f"{s}|a0_ref"]; sw=R["E3_cross_convention"][f"{s}|a0_ref"]; h=R["E4_cross_split"][f"{s}|a0_ref|holdout_last"]
    tr=np.mean([x[0] for x in t["tau_rmse_by_seed"]]); trlo=np.mean([x[1][0] for x in t["tau_rmse_by_seed"]]); trhi=np.mean([x[1][1] for x in t["tau_rmse_by_seed"]]); ts=np.mean([x[0] for x in t["tau_score_by_seed"]])
    top=np.mean(t["top1_retention_rmse"]); swp=np.mean(sw["top1_swap_rmse_vs_score_by_seed"])
    lab=f"{s} reference"; put(lab, uncertainty_half_width=round(e["median_half_width"],2), tau_resample_rmse=round(tr,2), tau_resample_rmse_low=round(trlo,2), tau_resample_rmse_high=round(trhi,2), tau_resample_score=round(ts,2), top1_retention_rmse=round(top,3), top1_swap_rmse_vs_score=round(swp,3), tau_holdout=round(h["tau_mean"],2), tau_holdout_low=round(h["ci_across_splits"][0],2), tau_holdout_high=round(h["ci_across_splits"][1],2))
    md.append(f"| {lab} | {e['median_half_width']:.2f} | {tr:.2f} | {trlo:.2f} | {trhi:.2f} | {ts:.2f} | {top:.3f} | {swp:.3f} | {h['tau_mean']:.2f} | {h['ci_across_splits'][0]:.2f} | {h['ci_across_splits'][1]:.2f} |")
md.append("\nTable 4. Negative controls under the reference convention. NC1: two seeds of the same probe compared as different methods (paired RMSE difference, 95 percent engine bootstrap interval, twin top one swap probability). NC2: mean Kendall tau between the real ranking and rankings under 200 permutations of the true RUL, with a percentile interval.\n")
md.append("| Cell | NC1 difference | NC1 CI low | NC1 CI high | NC1 twin swap | NC2 tau mean | NC2 low | NC2 high |\n|---|---|---|---|---|---|---|---|")
for s in subsets:
    for p,v in sorted(R["NC1_AA"][f"{s}|a0_ref"].items()):
        lab=f"{s} {p} twins"; put(lab, nc1_difference=round(v["diff"],2), nc1_ci_low=round(v["ci"][0],2), nc1_ci_high=round(v["ci"][1],2), nc1_twin_swap=round(v["twin_top1_swap_rate"],2))
        md.append(f"| {lab} | {v['diff']:.2f} | {v['ci'][0]:.2f} | {v['ci'][1]:.2f} | {v['twin_top1_swap_rate']:.2f} | | | |")
    pm=R["NC2_perm"][f"{s}|a0_ref"]; lab=f"{s} permutation"; put(lab, nc2_tau_mean=round(pm["tau_real_vs_permuted_mean"],2), nc2_low=round(pm["ci"][0],2), nc2_high=round(pm["ci"][1],2))
    md.append(f"| {lab} | | | | | {pm['tau_real_vs_permuted_mean']:.2f} | {pm['ci'][0]:.2f} | {pm['ci'][1]:.2f} |")
md.append("\nTable 5. Kendall tau between the probe ranking under the reference convention and under each alternative arm (RMSE ranking, engine bootstrap with 500 resamples pooled over seeds), with percentile intervals. Exploratory (E3).\n")
md.append("| Cell | Tau | Tau low | Tau high |\n|---|---|---|---|")
for k,v in sorted(R["E3_cross_convention"].items()):
    if "tau_rmse" in v and "|a0_ref|" in k:
        s,a1,a2=k.split("|"); lab=f"{s} {armname[a1]} vs {armname[a2]}"; put(lab, tau=round(v["tau_rmse"]["mean"],2), tau_low=round(v["tau_rmse"]["ci"][0],2), tau_high=round(v["tau_rmse"]["ci"][1],2))
        md.append(f"| {lab} | {v['tau_rmse']['mean']:.2f} | {v['tau_rmse']['ci'][0]:.2f} | {v['tau_rmse']['ci'][1]:.2f} |")
for lab,wl in (("a0",30),("a1",30),("a2",15),("a3",50)): put(lab, window_length=wl)
# harness-level facts for prose
N={"arms_decided":EV["discriminability"]["arms_decided_against_margin"],"arms_total":EV["discriminability"]["arms_total"],"aggregate":AGG}
open(f"{a.out}/tables.md","w").write("\n".join(md)+"\n"); json.dump({"aggregate":AGG},open(f"{a.out}/results.json","w"),indent=1); json.dump(N,open(f"{a.out}/numbers.json","w"),indent=1)
print("\n".join(md))
