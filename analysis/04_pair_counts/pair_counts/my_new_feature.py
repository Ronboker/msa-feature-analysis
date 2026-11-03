"""
Pair-count features for one multiple sequence alignment (MSA).

For every pair of sequences and every alignment column, the two characters are
counted as an unordered pair over the alphabet of 20 amino acids + gap ('-').
This gives 231 features: 210 amino-acid pairs (incl. 20 identical pairs such as
a_a), 20 amino-acid/gap pairs (e.g. -_a) and 1 gap/gap pair (-_-).
Characters outside the alphabet (e.g. X, B, Z) are skipped.

Sanity check: for an MSA with n sequences, L columns and only valid characters,
sum(features.values()) == n*(n-1)/2 * L.

The functions below are identical to those in my_new_feature.py
(copied from sp_alternative_overlay/test_on_example_data.py).

Usage:
    python my_new_feature.py <msa.fasta> [output.csv]
"""
import os
import sys
import numpy as np
import pandas as pd

ALPHABET = sorted(
    ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
     "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y", "-"],
    key=lambda c: (c == "-", c)
)
ALPHABET_SET = set(ALPHABET)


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


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    feats = build_feature_dict(path)
    _, m = parse_fasta(path)
    n, L = m.shape
    print(f"{os.path.basename(path)}: {n} sequences x {L} columns, "
          f"pairs counted = {sum(feats.values()):,} (max {n * (n - 1) // 2 * L:,})")
    if len(sys.argv) > 2:
        pd.DataFrame([{"code": os.path.basename(path), **feats}]).to_csv(sys.argv[2], index=False)
        print("written", sys.argv[2])
