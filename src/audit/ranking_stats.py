#!/usr/bin/env python3
"""ranking_stats.py: secondary estimands E1-E4 and negative controls from records.jsonl.

Engine-level bootstrap throughout (B resamples of engine ids with replacement, fixed seed).
Outputs analysis_results.json, CSV tables and figures under --out. Runs in the container.
"""
import argparse, json, hashlib, itertools
import numpy as np, pandas as pd

def wopen(path):
    """exFAT/virtiofs quirk seen 2026-09-14: open(path,'w') raised ENOENT on a writable mount; unlink then create, retry once."""
    import os, time
    for attempt in range(2):
        try:
            if os.path.exists(path): os.unlink(path)
            return open(path, "w")
        except OSError:
            if attempt: raise
            time.sleep(0.5)

def sha(p):
    h=hashlib.sha256(); h.update(open(p,"rb").read()); return h.hexdigest()

def kendall_tau(a, b):
    """tau-a between two rankings given as dicts probe->rank position."""
    keys=sorted(a); c=d=0
    for i,j in itertools.combinations(keys,2):
        s=np.sign((a[i]-a[j])*(b[i]-b[j])); c+= s>0; d+= s<0
    n=len(keys); return (c-d)/(n*(n-1)/2)

def order_to_rank(order): return {p:i for i,p in enumerate(order)}

def rank_from(M, idx, metric):
    vals={p:(float(np.sqrt(M[p][idx].mean())) if metric=="rmse" else float(M[p][idx].sum())) for p in M}
    return tuple(sorted(vals,key=lambda k:vals[k])), vals

def matrices(g, engines, probes, seed):
    E={}; S={}
    for p in probes:
        gp=g[g.probe==p]; gs=gp[gp.seed==seed] if gp.seed.nunique()>1 else gp
        gs=gs.set_index("engine").loc[engines]; E[p]=gs.sq_err.to_numpy(float); S[p]=gs.score.to_numpy(float)
    return E,S

def ci(x, lo=2.5, hi=97.5): return [float(np.percentile(x,lo)), float(np.percentile(x,hi))]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--records",default="/out/records.jsonl"); ap.add_argument("--out",default="/out")
    ap.add_argument("--n-boot",type=int,default=2000); ap.add_argument("--n-perm",type=int,default=200); a=ap.parse_args()
    from recload import load as _load
    df=_load(a.records); rng=np.random.default_rng(0)
    off=df[(df.split=="official")&(df["eval"]=="official")]
    probes=sorted(df.probe.unique().tolist()); stoch=[p for p in probes if df[df.probe==p].seed.nunique()>1]
    seeds=sorted(df[df.probe.isin(stoch)].seed.unique().tolist()) or [0]
    R={"inputs":{"records":a.records,"sha256":sha(a.records)},"probes":probes,"seeds":seeds,"n_boot":a.n_boot,
       "E1_mrd":{},"E2_tau_resample":{},"E3_cross_convention":{},"E4_cross_split":{},"NC1_AA":{},"NC2_perm":{},"official":{}}
    rows_forest=[]; rows_tau=[]
    for (subset, arm), g in off.groupby(["subset","arm"], sort=True):
        engines=sorted(g.engine.unique().tolist()); n=len(engines); key=f"{subset}|{arm}"
        boot=rng.integers(0,n,size=(a.n_boot,n)); full=np.arange(n)
        per_seed={"mrd":[], "tau_rmse":[], "tau_score":[], "top1_rmse":[], "top1_score":[], "swap_rmse_vs_score":[]}
        for s in seeds:
            E,S=matrices(g,engines,probes,s)
            o_r,v_r=rank_from(E,full,"rmse"); o_s,v_s=rank_from(S,full,"score")
            R["official"][f"{key}|seed{s}"]={"rmse":v_r,"score":v_s,"order_rmse":o_r,"order_score":o_s}
            # E1: adjacent-pair paired RMSE differences
            mrd={}
            for A,B in zip(o_r[:-1],o_r[1:]):
                d=np.sqrt(E[A][boot].mean(1))-np.sqrt(E[B][boot].mean(1)); c=ci(d)
                mrd[f"{A}-{B}"]={"diff":v_r[A]-v_r[B],"ci":c,"half_width":(c[1]-c[0])/2}
                rows_forest.append({"subset":subset,"arm":arm,"seed":s,"pair":f"{A}-{B}","diff":v_r[A]-v_r[B],"ci_low":c[0],"ci_high":c[1]})
            per_seed["mrd"].append(float(np.median([m["half_width"] for m in mrd.values()])))
            # E2: tau official vs resample, top-1 retention; E3 partial: rmse-vs-score top1 swap in resamples
            tr=[];ts=[];t1r=[];t1s=[];sw=[]
            rr=order_to_rank(o_r); rs=order_to_rank(o_s)
            for b in range(a.n_boot):
                ob,_=rank_from(E,boot[b],"rmse"); osb,_=rank_from(S,boot[b],"score")
                tr.append(kendall_tau(rr,order_to_rank(ob))); ts.append(kendall_tau(rs,order_to_rank(osb)))
                t1r.append(ob[0]==o_r[0]); t1s.append(osb[0]==o_s[0]); sw.append(ob[0]!=osb[0])
            per_seed["tau_rmse"].append((float(np.mean(tr)),ci(tr))); per_seed["tau_score"].append((float(np.mean(ts)),ci(ts)))
            per_seed["top1_rmse"].append(float(np.mean(t1r))); per_seed["top1_score"].append(float(np.mean(t1s))); per_seed["swap_rmse_vs_score"].append(float(np.mean(sw)))
            rows_tau.append({"subset":subset,"arm":arm,"seed":s,"tau_rmse_mean":float(np.mean(tr)),"tau_rmse_lo":ci(tr)[0],"tau_rmse_hi":ci(tr)[1],"tau_score_mean":float(np.mean(ts)),"tau_score_lo":ci(ts)[0],"tau_score_hi":ci(ts)[1],"top1_ret_rmse":float(np.mean(t1r)),"top1_ret_score":float(np.mean(t1s)),"top1_swap_rmse_vs_score":float(np.mean(sw)),"tau_rmse_vs_score_official":kendall_tau(rr,rs)})
        R["E1_mrd"][key]={"n_engines":n,"median_half_width_by_seed":per_seed["mrd"],"median_half_width":float(np.median(per_seed["mrd"]))}
        R["E2_tau_resample"][key]={"tau_rmse_by_seed":per_seed["tau_rmse"],"tau_score_by_seed":per_seed["tau_score"],"top1_retention_rmse":per_seed["top1_rmse"],"top1_retention_score":per_seed["top1_score"]}
        R["E3_cross_convention"].setdefault(key,{})["top1_swap_rmse_vs_score_by_seed"]=per_seed["swap_rmse_vs_score"]
        # NC1 A/A: seed twins of each stochastic probe
        if len(seeds)>1:
            nc={}
            for p in stoch:
                gp=g[g.probe==p]; e0=gp[gp.seed==seeds[0]].set_index("engine").loc[engines].sq_err.to_numpy(float); e1=gp[gp.seed==seeds[1]].set_index("engine").loc[engines].sq_err.to_numpy(float)
                d=np.sqrt(e0[boot].mean(1))-np.sqrt(e1[boot].mean(1)); c=ci(d); swap=float(np.mean(np.sqrt(e0[boot].mean(1))>np.sqrt(e1[boot].mean(1))))
                nc[p]={"diff":float(np.sqrt(e0.mean())-np.sqrt(e1.mean())),"ci":c,"covers_zero":bool(c[0]<=0<=c[1]),"twin_top1_swap_rate":swap}
            R["NC1_AA"][key]=nc
        # NC2 permutation: permute y_true across engines (same permutation for all probes), seed 0 predictions
        E,S=matrices(g,engines,probes,seeds[0]); yt=g[g.probe==probes[0]].drop_duplicates("engine").set_index("engine").loc[engines].y_true.to_numpy(float)
        preds={p:g[(g.probe==p)&((g.seed==seeds[0])|(~g.probe.isin(stoch)))].drop_duplicates("engine").set_index("engine").loc[engines].y_pred.to_numpy(float) for p in probes}
        o_r,_=rank_from(E,full,"rmse"); rr=order_to_rank(o_r); taus=[]
        for k in range(a.n_perm):
            yp=yt[rng.permutation(n)]; Ep={p:(preds[p]-yp)**2 for p in probes}; op,_=rank_from(Ep,full,"rmse"); taus.append(kendall_tau(rr,order_to_rank(op)))
        R["NC2_perm"][key]={"tau_real_vs_permuted_mean":float(np.mean(taus)),"ci":ci(taus),"n_perm":a.n_perm}
    # E3: cross-arm ranking agreement (official, seed-wise), via bootstrap tau between arms sharing engines
    for subset, g in off.groupby("subset"):
        arms=sorted(g.arm.unique()); engines=sorted(g.engine.unique().tolist()); n=len(engines); boot=rng.integers(0,n,size=(min(a.n_boot,500),n))
        for a1,a2 in itertools.combinations(arms,2):
            taus=[]
            for s in seeds:
                E1,_=matrices(g[g.arm==a1],engines,probes,s); E2,_=matrices(g[g.arm==a2],engines,probes,s)
                for b in range(len(boot)):
                    o1,_=rank_from(E1,boot[b],"rmse"); o2,_=rank_from(E2,boot[b],"rmse"); taus.append(kendall_tau(order_to_rank(o1),order_to_rank(o2)))
            R["E3_cross_convention"].setdefault(f"{subset}|{a1}|{a2}",{})["tau_rmse"]={"mean":float(np.mean(taus)),"ci":ci(taus)}
    # E4: cross-split
    ho=df[df.split.str.startswith("split")]
    for (subset,arm,ev), g in ho.groupby(["subset","arm","eval"]):
        oref=R["official"].get(f"{subset}|{arm}|seed{seeds[0]}",{}).get("order_rmse")
        if not oref: continue
        rr=order_to_rank(oref); taus=[]
        for sp, gs in g.groupby("split"):
            for s in sorted(gs[gs.probe.isin(stoch)].seed.unique().tolist()) or [0]:
                vals={}
                for p in probes:
                    gp=gs[gs.probe==p]; gq=gp[gp.seed==s] if gp.seed.nunique()>1 else gp
                    vals[p]=float(np.sqrt(gq.sq_err.mean()))
                o=tuple(sorted(vals,key=lambda k:vals[k])); taus.append(kendall_tau(rr,order_to_rank(o)))
        R["E4_cross_split"][f"{subset}|{arm}|{ev}"]={"n_splits":int(g.split.nunique()),"tau_mean":float(np.mean(taus)),"ci_across_splits":ci(taus),"taus":[float(t) for t in taus]}
    pd.DataFrame(rows_forest).to_csv(f"{a.out}/table_adjacent_pairs.csv",index=False); pd.DataFrame(rows_tau).to_csv(f"{a.out}/table_tau.csv",index=False)
    json.dump(R,wopen(f"{a.out}/analysis_results.json"),indent=1,default=float)
    print(json.dumps({k:R[k] for k in ("E1_mrd","NC2_perm")},indent=1,default=float)[:3000])
if __name__=="__main__": main()
