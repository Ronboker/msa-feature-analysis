"""First pair-count experiment: builds features_with_ron.csv and features_without_ron.csv from the raw C++ output
(features/raw_cpp_output/), with the 231 symbol-pair counts in canonical order (gap last).
Early experiment, superseded by data/builders/ and the Model A-E tables. Usage: python prepare_datasets.py
"""
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW_DIR = BASE / "features" / "raw_cpp_output"
OUT_DIR = BASE / "features"

ALPHABET = sorted(
    ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
     "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y", "-"],
    key=lambda c: (c == "-", c)
)

def canonical_key(a, b):
    a, b = a.lower(), b.lower()
    return f"{a}_{b}" if a <= b else f"{b}_{a}"

def all_pair_keys():
    seen, keys = set(), []
    for a in ALPHABET:
        for b in ALPHABET:
            k = canonical_key(a, b)
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return keys

RON_FEATURE_COLS = all_pair_keys()

dfs = []
for csv_file in sorted(RAW_DIR.glob("unified_stats_*.csv")):
    family_id = csv_file.stem.replace("unified_stats_", "")
    df = pd.read_csv(csv_file)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # drop phantom trailing-comma column
    df["code1"] = family_id
    dfs.append(df)

merged = pd.concat(dfs, ignore_index=True)
print(f"Merged shape: {merged.shape}")

with_ron_path = OUT_DIR / "features_with_ron.csv"
merged.to_csv(with_ron_path, index=False)
print(f"Saved WITH ron_feature: {with_ron_path} ({merged.shape[1]} cols)")

present_ron_cols = [c for c in RON_FEATURE_COLS if c in merged.columns]
print(f"Ron feature columns found: {len(present_ron_cols)} / {len(RON_FEATURE_COLS)}")

without_ron = merged.drop(columns=present_ron_cols)
without_ron_path = OUT_DIR / "features_without_ron.csv"
without_ron.to_csv(without_ron_path, index=False)
print(f"Saved WITHOUT ron_feature: {without_ron_path} ({without_ron.shape[1]} cols)")
