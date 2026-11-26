#!/usr/bin/env python3
"""figures.py: figures and tables from analysis_results.json, evaluation_report.json and harness records.
Runs in the container; writes vector (PDF) + 300 dpi PNG under /out/figures."""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def wopen(path):
    import time
    for attempt in range(2):
        try:
            if os.path.exists(path): os.unlink(path)
            return open(path,"w")
        except OSError:
            if attempt: raise
            time.sleep(0.5)

def tocsv(df, path):
    if os.path.exists(path): os.unlink(path)
    df.to_csv(path, index=False)

def save(fig, out, name):
    for ext in ("pdf","png"):
        p=f"{out}/figures/{name}.{ext}"
        if os.path.exists(p): os.unlink(p)
        fig.savefig(p, dpi=300 if ext=="png" else None, bbox_inches="tight")
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default="/out"); a=ap.parse_args()
    os.makedirs(f"{a.out}/figures",exist_ok=True)
    R=json.load(open(f"{a.out}/analysis_results.json")); EV=json.load(open(f"{a.out}/evaluation_report.json"))
    subsets=["FD001","FD002","FD003","FD004"]
    # Fig 1: primary outcome, LOO ranking-flip rate with 95% cluster-bootstrap CI per subset x arm x metric
    arms=EV["arms"]; rows=[]
    for k,v in arms.items():
        s,arm,met=k.split("|"); rows.append({"subset":s,"arm":arm,"metric":met,"est":v["estimate"],"lo":v["ci_low"],"hi":v["ci_high"],"n":v["n_units"]})
    df=pd.DataFrame(rows); tocsv(df, f"{a.out}/table1_flip_rates.csv")
    fig,axes=plt.subplots(1,4,figsize=(13,3.6),sharey=True)
    arm_order=["a0_ref","a1_nocap","a2_w15","a3_w50"]
    for ax,s in zip(axes,subsets):
        d=df[df.subset==s]
        for j,met in enumerate(["rmse","score"]):
            dd=d[d.metric==met].set_index("arm").reindex(arm_order)
            x=np.arange(len(arm_order))+(-0.18 if met=="rmse" else 0.18)
            ax.errorbar(x,dd.est,yerr=[dd.est-dd.lo,dd.hi-dd.est],fmt="o",capsize=3,label=("RMSE ranking" if met=="rmse" else "PHM08 score ranking"))
        ax.axhline(0.05,ls="--",color="grey",lw=1); ax.set_xticks(range(len(arm_order))); ax.set_xticklabels(["cap125,w30","no cap","w15","w50"],rotation=30,fontsize=8)
        ax.set_title(f"{s} (n={int(d.n.iloc[0])} test engines)",fontsize=10)
    axes[0].set_ylabel("leave one engine out ranking flip rate"); axes[0].legend(fontsize=8,loc="upper left")
    save(fig,a.out,"fig1_flip_rates")
    # Fig 2: adjacent-pair paired RMSE differences with engine-bootstrap CIs (reference arm, seed 0)
    T=pd.read_csv(f"{a.out}/table_adjacent_pairs.csv"); T0=T[(T.arm=="a0_ref")&(T.seed==T.seed.min())]
    fig,axes=plt.subplots(1,4,figsize=(14,3.9),gridspec_kw={"wspace":0.55})
    for ax,s in zip(axes,subsets):
        d=T0[T0.subset==s].reset_index(drop=True)
        ax.errorbar(d["diff"],range(len(d)),xerr=[d["diff"]-d.ci_low,d.ci_high-d["diff"]],fmt="s",capsize=3)
        ax.axvline(0,color="grey",lw=1); ax.axvspan(-1,1,color="orange",alpha=0.15,label="plus or minus one cycle")
        ax.set_yticks(range(len(d))); ax.set_yticklabels(d.pair,fontsize=8); ax.set_title(s,fontsize=10); ax.set_xlabel("paired ΔRMSE (cycles)")
        lo=min(d.ci_low.min(),-1.5); hi=max(d.ci_high.max(),1.5); pad=0.08*(hi-lo); ax.set_xlim(lo-pad,hi+pad)
    h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=1,fontsize=8,bbox_to_anchor=(0.5,-0.08),frameon=False)
    save(fig,a.out,"fig2_adjacent_pairs")
    # Fig 3: Kendall tau official vs resample (reference arm) and cross-split tau
    fig,ax=plt.subplots(figsize=(7,3.6)); xs=[]; labels=[]
    for i,s in enumerate(subsets):
        e=R["E2_tau_resample"].get(f"{s}|a0_ref")
        if e:
            m=[t[0] for t in e["tau_rmse_by_seed"]]; lo=[t[1][0] for t in e["tau_rmse_by_seed"]]; hi=[t[1][1] for t in e["tau_rmse_by_seed"]]
            ax.errorbar(i-0.15,np.mean(m),yerr=[[np.mean(m)-np.mean(lo)],[np.mean(hi)-np.mean(m)]],fmt="o",color="C0",capsize=3,label="official vs engine resample (RMSE)" if i==0 else None)
            m=[t[0] for t in e["tau_score_by_seed"]]; lo=[t[1][0] for t in e["tau_score_by_seed"]]; hi=[t[1][1] for t in e["tau_score_by_seed"]]
            ax.errorbar(i,np.mean(m),yerr=[[np.mean(m)-np.mean(lo)],[np.mean(hi)-np.mean(m)]],fmt="o",color="C1",capsize=3,label="official vs engine resample (score)" if i==0 else None)
        c=R["E4_cross_split"].get(f"{s}|a0_ref|holdout_last")
        if c: ax.errorbar(i+0.15,c["tau_mean"],yerr=[[c["tau_mean"]-c["ci_across_splits"][0]],[c["ci_across_splits"][1]-c["tau_mean"]]],fmt="s",color="C2",capsize=3,label="official vs engine-disjoint holdout (RMSE)" if i==0 else None)
    ax.axhline(0.8,ls="--",color="grey",lw=1); ax.set_xticks(range(4)); ax.set_xticklabels(subsets); ax.set_ylabel("Kendall tau"); ax.legend(fontsize=7); save(fig,a.out,"fig3_tau")
    # Fig 4: MRD vs number of test engines
    fig,ax=plt.subplots(figsize=(5,3.6))
    for s in subsets:
        for arm in arm_order:
            e=R["E1_mrd"].get(f"{s}|{arm}")
            if e: ax.scatter(e["n_engines"],e["median_half_width"],marker="o" if arm=="a0_ref" else "x",s=60 if arm=="a0_ref" else 40,color=f"C{subsets.index(s)}",label=s if arm=="a0_ref" else None)
    from matplotlib.lines import Line2D
    h,l=ax.get_legend_handles_labels(); h+= [Line2D([],[],marker="o",color="grey",ls="",label="reference convention"),Line2D([],[],marker="x",color="grey",ls="",label="alternative arms")]; l+=["reference convention","alternative arms"]
    ax.axhline(1.0,ls="--",color="grey",lw=1); ax.set_xlabel("official test engines"); ax.set_ylabel("median CI half width (cycles)"); ax.legend(h,l,fontsize=8); save(fig,a.out,"fig4_mrd_vs_n")
    # tables
    tab=[]
    for s in subsets:
        for arm in arm_order:
            k=f"{s}|{arm}|seed0"; o=R["official"].get(k)
            if o:
                for p,v in o["rmse"].items(): tab.append({"subset":s,"arm":arm,"probe":p,"rmse":round(v,2),"score":round(o["score"][p],1),"rank_rmse":o["order_rmse"].index(p)+1,"rank_score":o["order_score"].index(p)+1})
    tocsv(pd.DataFrame(tab), f"{a.out}/table2_official_probe_results.csv")
    nc=[]
    for k,v in R["NC1_AA"].items():
        for p,r in v.items(): nc.append({"cell":k,"probe":p,"diff":round(r["diff"],3),"ci_low":round(r["ci"][0],3),"ci_high":round(r["ci"][1],3),"covers_zero":r["covers_zero"],"twin_top1_swap":r["twin_top1_swap_rate"]})
    tocsv(pd.DataFrame(nc), f"{a.out}/table3_negative_controls.csv")
    print("figures + tables written")
if __name__=="__main__": main()
