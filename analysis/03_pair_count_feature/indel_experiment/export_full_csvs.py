"""
Writes the FULL versions of the 5 tables in lab/csv/ (the user's 1000-row
samples are moved to lab/csv/samples_1000_rows/ first, never deleted).

Every table is a column subset of merged_features.csv, in its row order, with
the exact column order of the user's sample:
  orthomam_first_model.csv    - the 159 baseline columns (= baseline_only, merged row order)
  merged_features_ordered.csv - all 390 columns
  Model_A.csv                 - no SoP except sp_go/sp_go_norm/sp_ge/sp_ge_norm + 231 pairs
  Model_B.csv                 - same as Model_A but only the 21 gap pairs; the sample lacked the
                                4 indel columns, they are appended at the end (as in model_b.csv)
  Model_C.csv                 - no SoP at all + 231 pairs

Checks that the first 1000 rows of every full table equal the sample.

Usage:
    python export_full_csvs.py
"""
import os
import shutil
from pathlib import Path

import pandas as pd

CSV_DIR = Path("../../../csv")
SAMPLES_DIR = CSV_DIR / "samples_1000_rows"
SRC = next(p for p in ["../merged_features.csv", "../../../merged_features.csv",
                       "../../../the data/merged_features.csv"] if os.path.isfile(p))
TABLES = ["orthomam_first_model", "merged_features_ordered", "Model_A", "Model_B", "Model_C"]
INDEL_COLS = ["sp_go", "sp_go_norm", "sp_ge", "sp_ge_norm"]
CHUNKSIZE = 100_000
DTYPES = {"code": str, "code1": str}


def main():
    SAMPLES_DIR.mkdir(exist_ok=True)
    for t in TABLES:
        if (CSV_DIR / f"{t}.csv").is_file() and not (SAMPLES_DIR / f"{t}.csv").is_file():
            shutil.move(CSV_DIR / f"{t}.csv", SAMPLES_DIR / f"{t}.csv")
    samples = {t: pd.read_csv(SAMPLES_DIR / f"{t}.csv", dtype=DTYPES) for t in TABLES}

    columns = {t: list(s.columns) for t, s in samples.items()}
    columns["Model_B"] += [c for c in INDEL_COLS if c not in columns["Model_B"]]

    header = pd.read_csv(SRC, nrows=0).columns
    for t, cols in columns.items():
        missing = set(cols) - set(header)
        assert not missing, f"{t}: columns not in {SRC}: {missing}"

    rows = 0
    for i, chunk in enumerate(pd.read_csv(SRC, dtype=DTYPES, chunksize=CHUNKSIZE)):
        for t, cols in columns.items():
            chunk[cols].to_csv(CSV_DIR / f"{t}.csv", mode="w" if i == 0 else "a", header=i == 0, index=False)
        rows += len(chunk)
        print(f"  {rows} rows")

    for t, s in samples.items():
        head = pd.read_csv(CSV_DIR / f"{t}.csv", nrows=len(s), dtype=DTYPES)
        assert head[list(s.columns)].equals(s), f"{t}: first rows differ from the sample"
        print(f"{t}: {rows} rows, {len(columns[t])} cols - first {len(s)} rows match the sample")
    print(f"DONE - samples kept in {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
