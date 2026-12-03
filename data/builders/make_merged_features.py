"""Builds csv/the data/merged_features.csv: the OrthoMaM feature table with the 231 pair counts (Serok et al.'s 153
features + 231 pair counts, 544,637 MSAs of 340 MSA-batches).

Input: merge_feature/ron_feature_experiment_full/combined_same_rows.csv (prepare_comparison_datasets.py: the
OrthoMaM table joined with the pair counts, rows without pair counts dropped). This step only puts the 231 pair-count
columns first and sorts the rows by (code1, code), the order every later table keeps.
Memory: the whole table is read at once (about 3 GB of RAM).
Usage: python make_merged_features.py [--src PATH] [--out PATH]
"""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]                # msa-feature-analysis
SRC = ROOT / "merge_feature" / "ron_feature_experiment_full" / "combined_same_rows.csv"
OUT = ROOT.parent / "csv" / "the data" / "merged_features.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    df = pd.read_csv(a.src, dtype={"code1": str, "code": str})
    pairs = [c for c in df.columns if len(c) == 3 and c[1] == "_"]
    assert len(pairs) == 231, len(pairs)
    df = df[pairs + [c for c in df.columns if c not in pairs]]
    df = df.sort_values(["code1", "code"], kind="mergesort")
    df.to_csv(a.out, index=False)
    print(f"{a.out}: {len(df):,} rows x {df.shape[1]} columns, {df.code1.nunique()} MSA-batches")


if __name__ == "__main__":
    main()
