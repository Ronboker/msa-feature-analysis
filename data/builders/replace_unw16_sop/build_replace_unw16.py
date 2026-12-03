"""
Follow-up (Ron): can the pairs also replace the 4 gap-only SoP features (sp_go, sp_go_norm, sp_ge, sp_ge_norm)?
Ron's expectation: probably not - pair counts don't know if a gap is an opening or an extension.
  Model_D_noUnwSoP.csv  = D minus 16 (12 pure-substitution + 4 gap-only)          (137 features) - control
  Model_D_unw2pairs.csv = D minus 16, plus the 231 raw pair counts (incl 21 gap pairs) (368 features)
Compare against model_d_subst2pairs (D-12+pairs): the only difference is the 4 gap-only features.
Resumable (build.progress). All inputs are only read.
"""
import os, time, pandas as pd
t0 = time.time()
CH = 50_000; KEYS = ["code1", "code"]
D_cols = list(pd.read_csv("../Model_D.csv", nrows=0).columns)
SUB = [c for c in D_cols if c.startswith("sp_") and ("_match" in c or "_mismatch" in c)]
GAP = ["sp_go", "sp_go_norm", "sp_ge", "sp_ge_norm"]
assert len(SUB) == 12 and all(g in D_cols for g in GAP)
keep = [c for c in D_cols if c not in SUB + GAP]
A_cols = list(pd.read_csv("../Model_A.csv", nrows=0).columns)
pairs = [c for c in A_cols if len(c) == 3 and c[1] == "_"]
assert len(pairs) == 231
done = int(open("build.progress").read()) if os.path.exists("build.progress") else 0
if done == -1: raise SystemExit("already complete")
first = done == 0; n = done * CH
sk = range(1, done * CH + 1)
rd = pd.read_csv("../Model_D.csv", chunksize=CH, dtype={"code1": str, "code": str}, skiprows=sk)
ra = pd.read_csv("../Model_A.csv", usecols=KEYS + pairs, chunksize=CH, dtype={"code1": str, "code": str}, skiprows=sk)
for d, a in zip(rd, ra):
    assert (d[KEYS].values == a[KEYS].values).all()
    base = d[keep].reset_index(drop=True)
    out = {"Model_D_noUnwSoP.csv": base,
           "Model_D_unw2pairs.csv": pd.concat([base, a[pairs].reset_index(drop=True)], axis=1)}
    for f, df in out.items():
        df.to_csv(f, mode="w" if first else "a", header=first, index=False)
    first = False; n += len(d); done += 1; open("build.progress", "w").write(str(done))
    if time.time() - t0 > 140: raise SystemExit(f"paused after {done} chunks - run again")
open("build.progress", "w").write("-1")
for f, df in out.items():
    print(f"{f}: {n} rows, {df.shape[1] - 6} features")
