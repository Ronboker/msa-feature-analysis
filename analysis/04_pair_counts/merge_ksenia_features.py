"""Adds the pair-count features (combined.csv) to the OrthoMaM feature table, matched on (code1, code).

Checks how many (code1, code) keys are shared with the production OrthoMaM and BAliBASE tables, removes duplicate
keys, and writes orthomam_features_with_pair_counts.csv. Paths are relative to the folder it is run from.
Usage: python merge_ksenia_features.py
"""
import pandas as pd
COMBINED_PATH = "combined.csv"
PRODUCTION_PATH = "orthomam_features_w_aligner_090426.csv"
BALIBASE_PATH = "balibase_features_w_aligner_090426.csv"
OUTPUT_PATH = "orthomam_features_with_pair_counts.csv"
KEY_COLS = ["code1", "code"]
# code1 values differ in style between datasets (orthomam/combined use plain
# numeric ids, balibase uses alphanumeric ids like "BBS20008") - forcing str
# dtype on both key columns everywhere keeps comparisons consistent.
KEY_DTYPES = {"code1": str, "code": str}
def load_combined_keys_deduped(path):
    keys_df = pd.read_csv(path, usecols=KEY_COLS, dtype=KEY_DTYPES)
    rows_before = len(keys_df)
    keys_df = keys_df.drop_duplicates(subset=KEY_COLS, keep="first")
    rows_after = len(keys_df)
    print(f"combined.csv rows before dedupe: {rows_before}")
    print(f"combined.csv rows after dedupe:  {rows_after}")
    print(f"duplicate rows dropped: {rows_before - rows_after}")
    return keys_df

def check_key_overlap(combined_keys_df, other_path, other_name):
    """Compare a set of (code1, code) keys against another file's keys."""
    other_keys_df = pd.read_csv(other_path, usecols=KEY_COLS, dtype=KEY_DTYPES)
    comparison = combined_keys_df.merge(other_keys_df, on=KEY_COLS, how="outer", indicator=True)
    counts = comparison["_merge"].value_counts()
    matched = counts.get("both", 0)
    only_in_combined = counts.get("left_only", 0)
    only_in_other = counts.get("right_only", 0)
    print(f"--- combined keys vs {other_name} ---")
    print(f"{other_name} unique keys:  {len(other_keys_df)}")
    print(f"matched (both):            {matched}")
    print(f"only in combined side:     {only_in_combined}")
    print(f"only in {other_name}:      {only_in_other}")
    return comparison

def find_foreign_families(combined_keys_df, ortho_path, bali_path):
    ortho_families = set(pd.read_csv(ortho_path, usecols=["code1"], dtype=KEY_DTYPES)["code1"].unique())
    bali_families = set(pd.read_csv(bali_path, usecols=["code1"], dtype=KEY_DTYPES)["code1"].unique())
    known_families = ortho_families | bali_families
    combined_families = set(combined_keys_df["code1"].unique())
    foreign_families = combined_families - known_families
    known_and_present = combined_families & known_families

    rows_in_foreign_families = combined_keys_df[
        combined_keys_df["code1"].isin(foreign_families)
    ]
    print(f"combined.csv distinct families:      {len(combined_families)}")
    print(f"  known (in orthomam or balibase):   {len(known_and_present)}")
    print(f"  foreign (in neither):               {len(foreign_families)}")
    print(f"  rows belonging to foreign families: {len(rows_in_foreign_families)}")
    return sorted(foreign_families, key=lambda x: int(x) if x.isdigit() else -1)

def load_combined_full_deduped_lowmem(path, chunksize=100_000):
    header = pd.read_csv(path, nrows=0).columns.tolist()
    dtype_map = {c: ("str" if c in KEY_COLS else "int32") for c in header}
    seen_keys = set()
    kept_chunks = []
    rows_before = 0
    for chunk in pd.read_csv(path, dtype=dtype_map, chunksize=chunksize):
        rows_before += len(chunk)
        is_new = []
        for key in zip(chunk["code1"], chunk["code"]):
            if key in seen_keys:
                is_new.append(False)
            else:
                is_new.append(True)
                seen_keys.add(key)
        kept_chunks.append(chunk[is_new])
    combined_dedup = pd.concat(kept_chunks, ignore_index=True)
    print(f"combined.csv rows before dedupe: {rows_before}")
    print(f"combined.csv rows after dedupe:  {len(combined_dedup)}")
    print(f"duplicate rows dropped: {rows_before - len(combined_dedup)}")
    return combined_dedup


def build_merged_output(combined_dedup_df, production_path, output_path, chunksize=50_000):
    total_rows_in = 0
    total_rows_out = 0
    first_chunk = True
    for chunk in pd.read_csv(production_path, dtype=KEY_DTYPES, chunksize=chunksize):
        total_rows_in += len(chunk)
        merged_chunk = chunk.merge(combined_dedup_df, on=KEY_COLS, how="left")
        total_rows_out += len(merged_chunk)
        merged_chunk.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,)
        first_chunk = False
    print(f"production rows read:   {total_rows_in}")
    print(f"output rows written:    {total_rows_out}")
    print(f"row count preserved:    {total_rows_in == total_rows_out}")


if __name__ == "__main__":
    combined_keys = load_combined_keys_deduped(COMBINED_PATH)
    print()
    check_key_overlap(combined_keys, PRODUCTION_PATH, "orthomam")
    print()
    foreign = find_foreign_families(combined_keys, PRODUCTION_PATH, BALIBASE_PATH)
    print(f"foreign family codes ({len(foreign)}) - excluded automatically by the merge below\n")
    combined_full = load_combined_full_deduped_lowmem(COMBINED_PATH)
    print()
    build_merged_output(combined_full, PRODUCTION_PATH, OUTPUT_PATH)
