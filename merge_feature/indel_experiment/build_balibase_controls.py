"""Night 27 Oct: BAliBASE control tables for the replication of the OrthoMaM checks.
  BAliBASE_Model_D_minus12.csv  = BAliBASE D without the 12 pure-substitution SoP (control D - 12, nothing added)
  BAliBASE_Model_E_minus4gap.csv = BAliBASE E without the 4 gap-only SoP (control D - 16 + pairs; base of E-learnedgap)
Reads the existing files only; writes only these 2 NEW files to lab/csv/balibase/. Skips a file that already exists.
Usage: python build_balibase_controls.py"""
import os
import pandas as pd

D = "../../../the data/balibase_features_w_aligner_090426.csv"
E = "../../../csv/balibase/BAliBASE_Model_E.csv"
OUT = "../../../csv/balibase"
TWELVE = ["sp_match_count", "sp_match_count_norm", "sp_mismatch_count", "sp_mismatch_count_norm",
          "sp_match_BLOSUM62", "sp_match_norm_BLOSUM62", "sp_mismatch_BLOSUM62", "sp_mismatch_norm_BLOSUM62",
          "sp_match_PAM250", "sp_match_norm_PAM250", "sp_mismatch_PAM250", "sp_mismatch_norm_PAM250"]
FOUR = ["sp_go", "sp_go_norm", "sp_ge", "sp_ge_norm"]

for src, drop, name in [(D, TWELVE, "BAliBASE_Model_D_minus12.csv"), (E, FOUR, "BAliBASE_Model_E_minus4gap.csv")]:
    dst = os.path.join(OUT, name)
    if os.path.exists(dst):
        print(f"{name} exists - skipped"); continue
    cols = pd.read_csv(src, nrows=0).columns
    missing = [c for c in drop if c not in cols]
    assert not missing, f"{src}: missing {missing}"
    keep = [c for c in cols if c not in drop]
    tmp = dst + ".tmp"
    n = 0
    for i, chunk in enumerate(pd.read_csv(src, usecols=keep, chunksize=50_000, dtype=str, engine="c")):
        chunk[keep].to_csv(tmp, mode="w" if i == 0 else "a", header=(i == 0), index=False)
        n += len(chunk)
    os.replace(tmp, dst)
    print(f"{name}: {n} rows, {len(keep)} columns (dropped {len(drop)})")
