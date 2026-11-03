"""
Builds model_a.csv, model_b.csv and model_c.csv from merged_features.csv (read-only).

model_a / model_b drop the SoP family except its indel part: of the 88 "sp_"
columns only sp_go, sp_go_norm, sp_ge, sp_ge_norm are kept (= SoP with
match/mismatch scored 0). All non-SoP baseline features are kept in all three.

model_a: + all 231 pair-count columns (210 aa/aa, 20 gap/aa, 1 gap/gap)
model_b: + only the 21 gap pair columns (-_a ... -_y, -_-) - no aa/aa pairs,
         so the model has no match/mismatch information at all.
model_c: all 88 "sp_" columns dropped + all 231 pair counts

export_full_csvs.py then writes the final tables in LAB1/csv/ (Model_A.csv, ...).

Usage:
    python build_model_datasets.py
"""
import os
import time

import pandas as pd

# merged_features.csv has lived in merge_feature/, lab/ and lab/the data/ - use whichever exists
SRC = next(p for p in ["../merged_features.csv", "../../../merged_features.csv", "../../../the data/merged_features.csv"] if os.path.isfile(p))
CHUNKSIZE = 100_000

INDEL_COLS = ["sp_go", "sp_go_norm", "sp_ge", "sp_ge_norm"]
LABEL_AND_ID_COLS = ["code", "code1", "aligner", "ssp_from_true", "dseq_from_true", "dpos_from_true"]


def is_pair_col(c: str) -> bool:
    return len(c) == 3 and c[1] == "_"


def main():
    header = pd.read_csv(SRC, nrows=0).columns.tolist()

    sp_cols = [c for c in header if c.startswith("sp_")]
    pair_cols = [c for c in header if is_pair_col(c)]
    gap_pair_cols = [c for c in pair_cols if c.startswith("-_")]
    aa_pair_cols = [c for c in pair_cols if c not in gap_pair_cols]

    assert len(sp_cols) == 88 and all(c in sp_cols for c in INDEL_COLS)
    assert len(pair_cols) == 231 and len(gap_pair_cols) == 21 and len(aa_pair_cols) == 210

    dropped_sp = [c for c in sp_cols if c not in INDEL_COLS]
    cols_a = [c for c in header if c not in dropped_sp]
    cols_b = [c for c in cols_a if c not in aa_pair_cols]
    cols_c = [c for c in header if c not in sp_cols]

    n_feat_a = len([c for c in cols_a if c not in LABEL_AND_ID_COLS])
    n_feat_b = len([c for c in cols_b if c not in LABEL_AND_ID_COLS])
    n_feat_c = len([c for c in cols_c if c not in LABEL_AND_ID_COLS])
    print(f"source cols: {len(header)} | sp_ dropped: {len(dropped_sp)} | sp_ kept: {INDEL_COLS}")
    print(f"model_a: {len(cols_a)} cols ({n_feat_a} model features)")
    print(f"model_b: {len(cols_b)} cols ({n_feat_b} model features)")
    print(f"model_c: {len(cols_c)} cols ({n_feat_c} model features)")

    start = time.time()
    rows = 0
    reader = pd.read_csv(SRC, dtype={"code1": str, "code": str},  chunksize=CHUNKSIZE)
    for i, chunk in enumerate(reader):
        first = i == 0
        chunk[cols_a].to_csv("model_a.csv", mode="w" if first else "a", header=first, index=False)
        chunk[cols_b].to_csv("model_b.csv", mode="w" if first else "a", header=first, index=False)
        chunk[cols_c].to_csv("model_c.csv", mode="w" if first else "a", header=first, index=False)
        rows += len(chunk)
        print(f"  chunk {i + 1}: {rows} rows ({time.time() - start:.0f}s)")

    print(f"DONE - {rows} rows written to model_a.csv, model_b.csv and model_c.csv")


if __name__ == "__main__":
    main()
