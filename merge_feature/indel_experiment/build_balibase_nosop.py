"""30 Oct: does BAliBASE need the SoP features at all, and is that because of the 2 GUIDANCE columns?
Builds NEW files only (skips existing):
  BAliBASE_Model_C_gap21.csv        = C (no SoP at all + 231 pairs) minus the 210 amino-acid pairs -> no SoP + 21 gap pairs (+ GUIDANCE)
  BAliBASE_Model_C_gap21_noguid.csv = the same without the 2 GUIDANCE columns
  BAliBASE_Model_B_noguid.csv       = B (4 gap-only SoP + 21 gap pairs) without the 2 GUIDANCE columns
Usage: python build_balibase_nosop.py [name]   (one name per call, or all)"""
import os
import sys
import pandas as pd
CSV = "../../../csv"; OUT = f"{CSV}/balibase"
hdr = lambda f: list(pd.read_csv(f, nrows=0).columns)
Bo = set(hdr(f"{CSV}/Model_B.csv")); AA210 = [c for c in hdr(f"{CSV}/Model_A.csv") if c not in Bo]
assert len(AA210) == 210 and all("-" not in c for c in AA210)
GUID = ["MEAN_RES_PAIR_SCORE", "MEAN_COL_SCORE"]
JOBS = {"C_gap21": ("BAliBASE_Model_C.csv", AA210), "C_gap21_noguid": ("BAliBASE_Model_C.csv", AA210 + GUID),
        "B_noguid": ("BAliBASE_Model_B.csv", GUID)}
for name in (sys.argv[1:] or JOBS):
    src, drop = JOBS[name]
    src, dst = f"{OUT}/{src}", f"{OUT}/BAliBASE_Model_{name}.csv"
    if os.path.exists(dst): print(dst, "exists - skipped"); continue
    cols = hdr(src); assert all(c in cols for c in drop), [c for c in drop if c not in cols]
    keep = [c for c in cols if c not in drop]; tmp = dst + ".tmp"; n = 0
    for i, ch in enumerate(pd.read_csv(src, usecols=keep, chunksize=50_000, dtype=str, engine="c")):
        ch[keep].to_csv(tmp, mode="w" if i == 0 else "a", header=(i == 0), index=False); n += len(ch)
    os.replace(tmp, dst)
    print(f"{os.path.basename(dst)}: {n} rows, {len(keep)} columns; SoP left: {[c for c in keep if c.startswith('sp_')]}; "
          f"GUIDANCE: {[c for c in keep if c in GUID]}; pair columns: {sum(len(c) == 3 and c[1] == '_' or ('-' in c and len(c) == 3) for c in keep)}")
