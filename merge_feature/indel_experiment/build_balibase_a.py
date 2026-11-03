"""BAliBASE Model A tables, same definition as OrthoMaM lab/csv/Model_A.csv:
   A = no SoP except the 4 gap-only (sp_go, sp_ge, raw + norm) + 231 pairs  (all 84 substitution / combined SoP removed)
  BAliBASE_Model_A.csv      = BAliBASE_Model_E.csv      minus the 72 SoP that E still has (E already lacks the 12)
  BAliBASE_Model_A_cons.csv = BAliBASE_Model_E_cons.csv minus the same 72 (= A + 3 consistency columns)
The 84 columns are read from the OrthoMaM tables themselves (Model_D.csv minus Model_A.csv), so the definition is identical.
Reads existing files only; writes only these 2 NEW files to lab/csv/balibase/ (skips a file that already exists).
Usage: python build_balibase_a.py"""
import os
import pandas as pd
CSV = "../../../csv"
OUT = f"{CSV}/balibase"
d_cols = pd.read_csv(f"{CSV}/Model_D.csv", nrows=0).columns
a_cols = set(pd.read_csv(f"{CSV}/Model_A.csv", nrows=0).columns)
DROP84 = [c for c in d_cols if c not in a_cols]
assert len(DROP84) == 84 and all(c.startswith("sp_") for c in DROP84), len(DROP84)
for src, name in [(f"{OUT}/BAliBASE_Model_E.csv", "BAliBASE_Model_A.csv"), (f"{OUT}/BAliBASE_Model_E_cons.csv", "BAliBASE_Model_A_cons.csv")]:
    dst = os.path.join(OUT, name)
    if os.path.exists(dst):
        print(f"{name} exists - skipped"); continue
    cols = pd.read_csv(src, nrows=0).columns
    drop = [c for c in DROP84 if c in cols]
    assert len(drop) == 72, (src, len(drop))
    keep = [c for c in cols if c not in drop]
    tmp = dst + ".tmp"; n = 0
    for i, chunk in enumerate(pd.read_csv(src, usecols=keep, chunksize=50_000, dtype=str, engine="c")):
        chunk[keep].to_csv(tmp, mode="w" if i == 0 else "a", header=(i == 0), index=False); n += len(chunk)
    os.replace(tmp, dst)
    print(f"{name}: {n} rows, {len(keep)} columns (dropped {len(drop)}; 4 gap SoP kept: {[c for c in ['sp_go','sp_go_norm','sp_ge','sp_ge_norm'] if c in keep]})")
