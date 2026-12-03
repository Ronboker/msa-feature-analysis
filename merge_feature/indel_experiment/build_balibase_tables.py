"""
Builds the BAliBASE feature tables that run_history.py trains on, by removing columns from existing tables.

The column groups are taken from the OrthoMaM tables (LAB1/csv/Model_A..D.csv), so the BAliBASE tables
have exactly the same definitions as the OrthoMaM ones:
  SUBST12   the 12 substitution-only SoP features (D without them = D-NoSubSoP)
  GAP_SOP4  the 4 gap-only SoP features (sp_go, sp_ge, raw + norm)
  SOP72     the other SoP features, which Model E still has (all 88 SoP minus GAP_SOP4 minus SUBST12)
  AA210     the 210 amino-acid pair counts (the 231 pairs minus the 21 gap pairs)
  STRUCT    the 2 FoldMason structure scores (MEAN_RES_PAIR_SCORE, MEAN_COL_SCORE) that only BAliBASE has

Input tables built elsewhere:
  LAB1/the data/balibase_features_w_aligner_090426.csv  Model D (the lab's 153 features + STRUCT)
  BAliBASE_Model_E.csv                                    ../pairs_balibase/build_balibase_csvs.py
  BAliBASE_Model_D_cons.csv, BAliBASE_Model_E_cons.csv    ../consistency/build_consistency_csv.py

Usage: python build_balibase_tables.py [table ...]   (no argument = all tables, in the order below)
A table that already exists is skipped.
"""
import os
import sys

import pandas as pd

CSV = "../../../csv"
OUT = f"{CSV}/balibase"
D_SRC = "../../../the data/balibase_features_w_aligner_090426.csv"


def header(path):
    return list(pd.read_csv(path, nrows=0).columns)


# column groups, from the OrthoMaM tables
D_COLS = header(f"{CSV}/Model_D.csv")
A_COLS = header(f"{CSV}/Model_A.csv")
B_COLS = set(header(f"{CSV}/Model_B.csv"))
C_COLS = set(header(f"{CSV}/Model_C.csv"))
SUBST12 = ["sp_match_count", "sp_match_count_norm", "sp_mismatch_count", "sp_mismatch_count_norm",
           "sp_match_BLOSUM62", "sp_match_norm_BLOSUM62", "sp_mismatch_BLOSUM62", "sp_mismatch_norm_BLOSUM62",
           "sp_match_PAM250", "sp_match_norm_PAM250", "sp_mismatch_PAM250", "sp_mismatch_norm_PAM250"]
GAP_SOP4 = ["sp_go", "sp_go_norm", "sp_ge", "sp_ge_norm"]
STRUCT = ["MEAN_RES_PAIR_SCORE", "MEAN_COL_SCORE"]
SOP84 = [c for c in D_COLS if c not in set(A_COLS)]       # Model A keeps only the 4 gap-only SoP
SOP72 = [c for c in SOP84 if c not in SUBST12]
AA210 = [c for c in A_COLS if c not in B_COLS]            # Model B keeps only the 21 gap pairs
assert len(SOP84) == 84 and all(c.startswith("sp_") for c in SOP84), len(SOP84)
assert len(SOP72) == 72
assert len(AA210) == 210 and all("-" not in c for c in AA210)
assert [c for c in A_COLS if c not in C_COLS] == GAP_SOP4  # Model C = Model A without the 4 gap-only SoP

# table name: (source table, columns to remove). Later tables are built from earlier ones.
TABLES = {
    # the A / B / C ladder, as on OrthoMaM
    "A": ("BAliBASE_Model_E.csv", SOP72),          # no SoP except the 4 gap-only + 231 pairs
    "A_cons": ("BAliBASE_Model_E_cons.csv", SOP72),  # A + the 3 consistency columns
    "B": ("BAliBASE_Model_A.csv", AA210),          # 4 gap-only SoP + 21 gap pairs
    "C": ("BAliBASE_Model_A.csv", GAP_SOP4),       # no SoP at all + 231 pairs
    # D and E without the structure scores, as on OrthoMaM (no consistency information at all)
    "D_noguid": (D_SRC, STRUCT),
    "E_noguid": ("BAliBASE_Model_E.csv", STRUCT),
    # controls
    "D_minus12": (D_SRC, SUBST12),                 # D-NoSubSoP, nothing added
    "E_minus4gap": ("BAliBASE_Model_E.csv", GAP_SOP4),  # E-NoGapSoP
    "E_gap21": ("BAliBASE_Model_E.csv", AA210),    # D-NoSubSoP + only the 21 gap pairs
    # does BAliBASE need any SoP, and is that thanks to the 2 structure scores?
    "C_gap21": ("BAliBASE_Model_C.csv", AA210),    # no SoP + 21 gap pairs
    "C_gap21_noguid": ("BAliBASE_Model_C.csv", AA210 + STRUCT),
    "B_noguid": ("BAliBASE_Model_B.csv", STRUCT),
    # our consistency without the structure scores: can it take their place?
    "D_cons_nostruct": ("BAliBASE_Model_D_cons.csv", STRUCT),
}


def drop_columns(src, drop, dst):
    """write src without the columns in drop to dst, in chunks (via a .tmp file, so a crash leaves no half table)"""
    cols = header(src)
    missing = [c for c in drop if c not in cols]
    assert not missing, f"{src}: missing {missing[:5]}"
    keep = [c for c in cols if c not in drop]
    tmp = dst + ".tmp"
    n = 0
    for i, chunk in enumerate(pd.read_csv(src, usecols=keep, chunksize=50_000, dtype=str, engine="c")):
        chunk[keep].to_csv(tmp, mode="w" if i == 0 else "a", header=(i == 0), index=False)
        n += len(chunk)
    os.replace(tmp, dst)
    print(f"{os.path.basename(dst)}: {n} rows, {len(keep)} columns (dropped {len(drop)})")


def main():
    for name in sys.argv[1:] or TABLES:
        src, drop = TABLES[name]
        if not src.startswith(".."):
            src = f"{OUT}/{src}"
        dst = f"{OUT}/BAliBASE_Model_{name}.csv"
        if os.path.exists(dst):
            print(f"{os.path.basename(dst)} exists - skipped")
            continue
        drop_columns(src, drop, dst)


if __name__ == "__main__":
    main()
