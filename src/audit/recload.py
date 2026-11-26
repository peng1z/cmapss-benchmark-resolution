"""recload.py: memory-lean loader for records.jsonl (3.4M rows). Streams lines in chunks, keeps only
the columns the statistics need, and converts each chunk to typed arrays before reading the next, so
peak memory stays near the final frame size. Replaces pd.read_json(lines=True), which exhausted the
8 GB Docker VM on the combined file."""
import json, numpy as np, pandas as pd
COLS=["subset","arm","split","eval","probe","seed","engine","y_true","y_pred","sq_err","score"]
STR=("subset","arm","split","eval","probe"); INT=("seed","engine"); FLT=("y_true","y_pred","sq_err","score")
def load(path, cols=COLS, chunk=200000):
    chunks=[]; buf={c:[] for c in cols}
    def flush():
        if not buf[cols[0]]: return
        d={}
        for c in cols:
            if c in STR: d[c]=pd.Categorical(buf[c])
            elif c in INT: d[c]=np.asarray(buf[c],dtype=np.int32)
            else: d[c]=np.asarray(buf[c],dtype=np.float64)
        chunks.append(pd.DataFrame(d))
        for c in cols: buf[c].clear()
    with open(path,"r") as f:
        for i,line in enumerate(f):
            if not line.strip(): continue
            r=json.loads(line)
            for c in cols: buf[c].append(r.get(c))
            if (i+1)%chunk==0: flush()
    flush()
    df=pd.concat(chunks, ignore_index=True)
    for c in STR:
        if c in df: df[c]=df[c].astype(str).astype("category")
    return df
