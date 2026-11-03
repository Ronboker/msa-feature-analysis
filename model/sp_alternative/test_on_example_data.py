"""
Local check of the pair-count feature on real data, before running it on the whole dataset on the server.

Runs the same counting as my_new_feature.py on every MSA file of one family (23410) and writes all
the results into one CSV.

Usage:
    python test_on_example_data.py
"""
import os
import time
import pandas as pd
import numpy as np

ALPHABET = sorted(
    ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
     "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y", "-"],
    key=lambda c: (c == "-", c)
)
ALPHABET_SET = set(ALPHABET)

# the same functions as in my_new_feature.py, unchanged

def _alphbetic_pair_key(a, b):
    if a <= b:
        return f"{a.lower()}_{b.lower()}"
    return f"{b.lower()}_{a.lower()}"

def _all_pair_keys():
    seen = set()
    keys = []
    for a in ALPHABET:
        for b in ALPHABET:
            key = _alphbetic_pair_key(a, b)
            if key not in seen:
                seen.add(key)
                keys.append(key)
    return keys

def make_empty_dict():
    return {k: 0 for k in _all_pair_keys()}

def parse_fasta(fasta_path):
    headers = []
    raw_seqs = []
    current_header = None
    current_chunks = []
    with open(fasta_path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None:
                    raw_seqs.append("".join(current_chunks))
                current_header = line[1:].strip()
                headers.append(current_header)
                current_chunks = []
            else:
                current_chunks.append(line.upper())
    if current_header is not None:
        raw_seqs.append("".join(current_chunks))
    rows = [list(seq) for seq in raw_seqs]
    matrix = np.array(rows)
    return headers, matrix

def count_column_pairs(col_a, col_b):
    counts = make_empty_dict()
    for ch_a, ch_b in zip(col_a, col_b):
        if ch_a not in ALPHABET_SET or ch_b not in ALPHABET_SET:
            continue
        key = _alphbetic_pair_key(ch_a, ch_b)
        counts[key] += 1
    return counts

def build_feature_dict(fasta_path):
    headers, matrix = parse_fasta(fasta_path)
    n_seqs = matrix.shape[0]
    if n_seqs < 2:
        raise ValueError(f"{os.path.basename(fasta_path)} cannot count pairs.")
    totals = make_empty_dict()
    for i in range(n_seqs):
        for j in range(i + 1, n_seqs):
            row_i = matrix[i, :]
            row_j = matrix[j, :]
            pair_counts = count_column_pairs(row_i, row_j)
            for k, v in pair_counts.items():
                totals[k] += v
    return totals

# loop over all files of one family and collect one table

def test_on_family(family_folder, code1, output_csv, flush_every=50, time_budget_sec=None):
    """
    Computes the features of every file in family_folder. Files that are not a valid MSA
    (for example a tree file) are skipped with a message, as in build_all_files_dict.

    The family has 1,606 files, so the results are written every flush_every files. A stopped run
    continues where it stopped when started again. With time_budget_sec the function stops by itself
    after that many seconds, between two files.
    """
    start = time.time()
    filenames = sorted(os.listdir(family_folder))

    # files already in the output of an earlier run (by the code column) are skipped
    already_done = set()
    if os.path.isfile(output_csv):
        existing = pd.read_csv(output_csv, usecols=["code"])
        already_done = set(existing["code"])
        print(f"{len(already_done)} MSAs were already computed - skipping them.")

    buffer = []          # rows not written yet
    processed = 0
    skipped = []

    def flush():
        """Appends the rows in buffer to the output file and empties it."""
        nonlocal buffer
        if not buffer:
            return
        df = pd.DataFrame(buffer)
        write_header = not os.path.isfile(output_csv)
        df.to_csv(output_csv, mode="a", header=write_header, index=False)
        buffer = []

    for i, fname in enumerate(filenames, start=1):
        if fname in already_done:
            continue

        if time_budget_sec is not None and (time.time() - start) > time_budget_sec:
            print(f"Time budget of {time_budget_sec} s used - stopping; run again to continue.")
            break

        fpath = os.path.join(family_folder, fname)
        try:
            features = build_feature_dict(fpath)
            features["code1"] = code1
            features["code"] = fname
            buffer.append(features)
            processed += 1
        except Exception as e:
            skipped.append((fname, str(e)))

        if len(buffer) >= flush_every:
            flush()

        if i % 200 == 0:
            print(f"...{i}/{len(filenames)} files checked")

    flush()

    elapsed = time.time() - start
    print(f"\nThis run: {processed} new MSAs computed, {len(skipped)} skipped.")
    print(f"Run time: {elapsed:.1f} s")
    print(f"Saved to: {output_csv}")
    if skipped:
        print("Skipped files:")
        for fname, reason in skipped[:10]:
            print(f"  {fname}: {reason}")
    return output_csv


if __name__ == "__main__":
    FAMILY_FOLDER = "example_data/alternative_msas/23410"
    CODE1 = "23410"
    OUTPUT_CSV = "example_data_test_23410_features.csv"
    # stops after about 150 s; the next run continues
    test_on_family(FAMILY_FOLDER, CODE1, OUTPUT_CSV, time_budget_sec=150)
