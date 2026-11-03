"""
The 231 pair-count features of my_new_feature.py, computed fast: the same numbers, different arithmetic.

my_new_feature.py loops over every pair of sequences (i < j) and every column and counts the unordered
character pair (20 amino acids + '-', characters like X/B/Z skipped). Equivalent per column: if character
k appears c_k times in the column, the column contributes
    c_k * (c_k - 1) / 2   pairs  k_k        (both sequences have k)
    c_k * c_l             pairs  k_l, k<l   (one has k, the other l)
Summed over columns: one matrix product instead of n*(n-1)/2 Python loops (~100-1000x faster).
Feature names and order are exactly those of my_new_feature.py (a_a, a_c, ..., -_a, ..., -_-).
"""
import numpy as np

ALPHABET = sorted(["A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
                   "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y", "-"], key=lambda c: (c == "-", c))


def _key(a, b):                       # identical to my_new_feature._alphbetic_pair_key
    return f"{a.lower()}_{b.lower()}" if a <= b else f"{b.lower()}_{a.lower()}"


def _all_keys():                      # identical order to my_new_feature._all_pair_keys
    seen, keys = set(), []
    for a in ALPHABET:
        for b in ALPHABET:
            k = _key(a, b)
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


PAIR_KEYS = _all_keys()               # 231 names
_LOOKUP = np.full(256, 255, dtype=np.uint8)
for _i, _c in enumerate(ALPHABET):
    _LOOKUP[ord(_c)] = _i
    _LOOKUP[ord(_c.lower())] = _i     # my_new_feature upper-cases the sequences
_PAIR_INDEX = {}
for _a in range(21):
    for _b in range(21):
        _PAIR_INDEX[(_a, _b)] = PAIR_KEYS.index(_key(ALPHABET[_a], ALPHABET[_b]))


def read_fasta_matrix(path):
    """n x L uint8 matrix of character indices (255 = not in the alphabet)"""
    seqs, cur = [], None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    seqs.append("".join(cur))
                cur = []
            else:
                cur.append(line)
    if cur is not None:
        seqs.append("".join(cur))
    if len(seqs) < 2:
        raise ValueError(f"{path}: fewer than 2 sequences (broken/empty file)")
    L = max(len(s) for s in seqs)
    if any(len(s) != L for s in seqs):
        raise ValueError(f"{path}: sequences of different lengths")
    return _LOOKUP[np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), L)]


def pair_counts(matrix):
    """dict feature -> count for one MSA (matrix from read_fasta_matrix)"""
    n, L = matrix.shape
    if n < 2:
        raise ValueError("cannot count pairs with fewer than 2 sequences")
    valid = matrix != 255
    C = np.zeros((L, 21), dtype=np.int64)                     # C[col, k] = how often character k is in col
    cols = np.broadcast_to(np.arange(L), matrix.shape)[valid]
    np.add.at(C, (cols, matrix[valid]), 1)
    M = C.T @ C                                               # M[k,l] = sum over columns of c_k * c_l
    out = np.zeros(len(PAIR_KEYS), dtype=np.int64)
    for a in range(21):
        out[_PAIR_INDEX[(a, a)]] += (M[a, a] - C[:, a].sum()) // 2
        for b in range(a + 1, 21):
            out[_PAIR_INDEX[(a, b)]] += M[a, b]
    return dict(zip(PAIR_KEYS, out.tolist()))


def pair_counts_file(path):
    return pair_counts(read_fasta_matrix(path))
