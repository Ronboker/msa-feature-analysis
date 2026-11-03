"""More BAliBASE ladder tables (same definitions as OrthoMaM lab/csv/Model_B.csv, Model_C.csv):
  BAliBASE_Model_B.csv     = BAliBASE A without the 210 amino-acid pairs (only the 21 gap pairs left), = OrthoMaM Model_A minus Model_B columns
  BAliBASE_Model_C.csv     = BAliBASE A without the 4 gap-only SoP (no SoP at all + 231 pairs),       = OrthoMaM Model_A minus Model_C columns
  BAliBASE_Model_D_noguid.csv / BAliBASE_Model_E_noguid.csv = D / E without the 2 GUIDANCE columns (MEAN_RES_PAIR_SCORE, MEAN_COL_SCORE)
     that the lab's BAliBASE table has and the OrthoMaM table does not -> the OrthoMaM-like D and E (no consistency at all).
Reads existing files only; writes only these NEW files to lab/csv/balibase/ (skips a file that already exists).
Usage: python build_balibase_bc.py   (after build_balibase_a.py)"""
import os
import pandas as pd
CSV = "../../../csv"; OUT = f"{CSV}/balibase"
hdr = lambda f: list(pd.read_csv(f, nrows=0).columns)
A, B, C = hdr(f"{CSV}/Model_A.csv"), set(hdr(f"{CSV}/Model_B.csv")), set(hdr(f"{CSV}/Model_C.csv"))
DROP_B = [c for c in A if c not in B]; DROP_C = [c for c in A if c not in C]; GUID = ["MEAN_RES_PAIR_SCORE", "MEAN_COL_SCORE"]
assert len(DROP_B) == 210 and DROP_C == ["sp_go", "sp_go_norm", "sp_ge", "sp_ge_norm"], (len(DROP_B), DROP_C)
JOBS = [(f"{OUT}/BAliBASE_Model_A.csv", DROP_B, "BAliBASE_Model_B.csv"),
        (f"{OUT}/BAliBASE_Model_A.csv", DROP_C, "BAliBASE_Model_C.csv"),
        ("../../../the data/balibase_features_w_aligner_090426.csv", GUID, "BAliBASE_Model_D_noguid.csv"),
        (f"{OUT}/BAliBASE_Model_E.csv", GUID, "BAliBASE_Model_E_noguid.csv")]
for src, drop, name in JOBS:
    dst = os.path.join(OUT, name)
    if os.path.exists(dst):
        print(f"{name} exists - skipped"); continue
    cols = hdr(src); missing = [c for c in drop if c not in cols]
    assert not missing, (src, missing[:5])
    keep = [c for c in cols if c not in drop]; tmp = dst + ".tmp"; n = 0
    for i, chunk in enumerate(pd.read_csv(src, usecols=keep, chunksize=50_000, dtype=str, engine="c")):
        chunk[keep].to_csv(tmp, mode="w" if i == 0 else "a", header=(i == 0), index=False); n += len(chunk)
    os.replace(tmp, dst); print(f"{name}: {n} rows, {len(keep)} columns (dropped {len(drop)})")
