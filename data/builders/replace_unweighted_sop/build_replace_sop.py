"""
Research question (Ron): can the pair features REPLACE the unweighted SoP features?
Model D (153 features) has 88 SoP features. KEPT: every SoP that combines substitutions with gap penalties
(the GO/GE combinations, weighted and unweighted - pairs cannot replace those) and the 4 gap-only features.
REPLACED: the 12 pure-substitution SoP features (match/mismatch: plain counts, BLOSUM62, PAM250; raw + _norm).

  Model_D_noSubstSoP.csv     = D minus the 12                                   (141 features)  - control: how much do they matter at all?
  Model_D_subst2pairs.csv    = D minus the 12, plus the 231 raw pair counts     (372 features)
  Model_D_subst2dayhoff.csv  = D minus the 12, plus the 28 Dayhoff group counts (169 features)
Resumable: re-run to continue if it pauses (progress in build.progress).
Rows are aligned with Model_D.csv / Model_A.csv / aa_groups_A/Model_A_dayhoff.csv (same order, checked per chunk).
All inputs are only read.
"""
import os, time, pandas as pd
t0 = time.time()
CH = 50_000; KEYS = ["code1", "code"]
D_cols = list(pd.read_csv("../Model_D.csv", nrows=0).columns)
UNW = [c for c in D_cols if c.startswith("sp_") and ("_match" in c or "_mismatch" in c)]
assert len(UNW) == 12, (len(UNW), UNW)
keep = [c for c in D_cols if c not in UNW]
A_cols = list(pd.read_csv("../Model_A.csv", nrows=0).columns)
pairs = [c for c in A_cols if len(c) == 3 and c[1] == "_"]
H_cols = list(pd.read_csv("../aa_groups_A/Model_A_dayhoff.csv", nrows=0).columns)
groups = [c for c in H_cols if c.startswith("grp_") or c == "-_-"]
done = int(open("build.progress").read()) if os.path.exists("build.progress") else 0
if done == -1: raise SystemExit("already complete")
first = done == 0; n = done * CH
sk = range(1, done * CH + 1)
rd = pd.read_csv("../Model_D.csv", chunksize=CH, dtype={"code1": str, "code": str}, skiprows=sk)
ra = pd.read_csv("../Model_A.csv", usecols=KEYS + pairs, chunksize=CH, dtype={"code1": str, "code": str}, skiprows=sk)
rh = pd.read_csv("../aa_groups_A/Model_A_dayhoff.csv", usecols=KEYS + groups, chunksize=CH, dtype={"code1": str, "code": str}, skiprows=sk)
for d, a, h in zip(rd, ra, rh):
    assert (d[KEYS].values == a[KEYS].values).all() and (d[KEYS].values == h[KEYS].values).all()
    base = d[keep].reset_index(drop=True)
    out = {"Model_D_noSubstSoP.csv": base,
           "Model_D_subst2pairs.csv": pd.concat([base, a[pairs].reset_index(drop=True)], axis=1),
           "Model_D_subst2dayhoff.csv": pd.concat([base, h[groups].reset_index(drop=True)], axis=1)}
    for f, df in out.items():
        df.to_csv(f, mode="w" if first else "a", header=first, index=False)
    first = False; n += len(d); done += 1; open("build.progress", "w").write(str(done))
    if time.time() - t0 > 140: raise SystemExit(f"paused after {done} chunks - run again")
open("build.progress", "w").write("-1")
for f, df in out.items():
    print(f"{f}: {n} rows, {df.shape[1] - 6} features")
