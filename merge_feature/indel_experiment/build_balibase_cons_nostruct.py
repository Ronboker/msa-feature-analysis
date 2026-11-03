"""31 Oct: our GUIDANCE-like consistency WITHOUT the 2 structure (FoldMason) scores on BAliBASE.
Can consistency, which needs no protein structure, take the place of the structure scores?
New file only: csv/balibase/BAliBASE_Model_D_cons_nostruct.csv = BAliBASE_Model_D_cons.csv minus MEAN_RES_PAIR_SCORE, MEAN_COL_SCORE.
Usage: python build_balibase_cons_nostruct.py"""
import os, pandas as pd
src = "../../../csv/balibase/BAliBASE_Model_D_cons.csv"; dst = "../../../csv/balibase/BAliBASE_Model_D_cons_nostruct.csv"
if os.path.exists(dst): raise SystemExit(dst + " exists - skipped")
cols = list(pd.read_csv(src, nrows=0).columns); drop = ["MEAN_RES_PAIR_SCORE", "MEAN_COL_SCORE"]; assert all(c in cols for c in drop)
keep = [c for c in cols if c not in drop]; tmp = dst + ".tmp"; n = 0
for i, ch in enumerate(pd.read_csv(src, usecols=keep, chunksize=50_000, dtype=str, engine="c")):
    ch[keep].to_csv(tmp, mode="w" if i == 0 else "a", header=(i == 0), index=False); n += len(ch)
os.replace(tmp, dst); print(dst, n, "rows", len(keep), "columns")
