#!/usr/bin/env python3
"""derive_records.py: per-engine harness records for evaluate.py / calibration_pilot.py.

Primary registered outcome (absolute rule): per test engine, the leave-one-engine-out
ranking-flip indicator. For a subset S, convention c (metric rmse|score, protocol arm a)
and seed s, rank the K probes on the official test set; for each engine i recompute the
ranking without engine i; flip=1 if the order of the K probes changes. The unit is the
engine; rows per unit = conventions x seeds. Deterministic probes (single fit) are reused
at every seed. Also writes pilot_summary.json with descriptive MRD estimates (engine
bootstrap half-widths of paired RMSE differences), which are NOT the registered primary.
"""
import argparse, json, hashlib, itertools, os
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

def rank_order(metric_by_probe):
    return tuple(sorted(metric_by_probe, key=lambda k: metric_by_probe[k]))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--records",default="/out/records.jsonl"); ap.add_argument("--out",default="/out")
    ap.add_argument("--n-boot",type=int,default=2000); a=ap.parse_args()
    from recload import load as _load
    df=_load(a.records)
    df=df[(df.split=="official")&(df["eval"]=="official")]
    seeds=sorted(df[df.probe.isin(["rf","hgb","mlp","cnn"])].seed.unique().tolist()) or [0]
    probes=sorted(df.probe.unique().tolist())
    rows=[]; summary={"mrd":{}, "official":{}}
    rng=np.random.default_rng(0)
    for (subset, arm), g in df.groupby(["subset","arm"], sort=True):
        engines=sorted(g.engine.unique().tolist()); n=len(engines)
        # error matrix per seed: probe -> array over engines (sq err and score contribution)
        for s in seeds:
            E={}; SC={}
            for p in probes:
                gp=g[g.probe==p]; gs=gp[gp.seed==s] if gp.seed.nunique()>1 else gp
                gs=gs.set_index("engine").loc[engines]
                E[p]=gs.sq_err.to_numpy(float); SC[p]=gs.score.to_numpy(float)
            full={"rmse":{p:float(np.sqrt(E[p].mean())) for p in probes},
                  "score":{p:float(SC[p].sum()) for p in probes}}
            summary["official"][f"{subset}|{arm}|seed{s}"]=full
            for metric,M in (("rmse",E),("score",SC)):
                order_full=rank_order(full[metric])
                top_full=order_full[0]
                for idx,eng in enumerate(engines):
                    mask=np.ones(n,bool); mask[idx]=False
                    loo={p:(float(np.sqrt(M[p][mask].mean())) if metric=="rmse" else float(M[p][mask].sum())) for p in probes}
                    o=rank_order(loo)
                    rows.append({"unit":f"{subset}-{eng}","engine":int(eng),"subset":subset,"arm":arm,"metric":metric,
                                 "method":f"{subset}|{arm}|{metric}","seed":int(s),
                                 "flip":int(o!=order_full),"top1_flip":int(o[0]!=top_full)})
        # descriptive MRD: engine-bootstrap half-width of paired RMSE difference for adjacent pairs (seed 0 ranking)
        s0=seeds[0]; E0={}
        for p in probes:
            gp=g[g.probe==p]; gs=gp[gp.seed==s0] if gp.seed.nunique()>1 else gp
            E0[p]=gs.set_index("engine").loc[engines].sq_err.to_numpy(float)
        order=rank_order({p:float(np.sqrt(E0[p].mean())) for p in probes})
        boot_idx=rng.integers(0,n,size=(a.n_boot,n))
        mrd={}
        for A,B in zip(order[:-1],order[1:]):
            d=np.sqrt(E0[A][boot_idx].mean(1))-np.sqrt(E0[B][boot_idx].mean(1))
            lo,hi=np.percentile(d,[2.5,97.5]); mrd[f"{A}-{B}"]={"diff":float(np.sqrt(E0[A].mean())-np.sqrt(E0[B].mean())),"ci":[float(lo),float(hi)],"half_width":float((hi-lo)/2)}
        summary["mrd"][f"{subset}|{arm}"]={"n_engines":n,"adjacent_pairs":mrd,"median_half_width":float(np.median([v["half_width"] for v in mrd.values()]))}
    out=f"{a.out}/harness_records.jsonl"
    content="".join(json.dumps(r)+"\n" for r in rows)
    with wopen(out) as f:
        f.write(content); f.flush(); os.fsync(f.fileno())
    # hash the bytes we wrote: the exFAT/virtiofs mount can report ENOENT on immediate read-back of a new file
    summary["inputs"]={"records":a.records,"records_sha256":sha(a.records)}; summary["harness_records_sha256"]=hashlib.sha256(content.encode()).hexdigest(); summary["n_rows"]=len(rows)
    # per-arm flip rates (descriptive, no interval; the harness supplies intervals)
    hr=pd.DataFrame(rows); summary["flip_rates"]=hr.groupby("method")[["flip","top1_flip"]].mean().round(4).to_dict("index")
    json.dump(summary,wopen(f"{a.out}/pilot_summary.json"),indent=1)
    print(json.dumps({"rows":len(rows),"flip_rates":summary["flip_rates"],"mrd":{k:v["median_half_width"] for k,v in summary["mrd"].items()}},indent=1))
if __name__=="__main__": main()
