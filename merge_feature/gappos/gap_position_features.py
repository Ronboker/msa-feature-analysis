"""
Gap-POSITION features for one MSA (FASTA). Model D already counts gaps by length / by #sequences;
these add WHERE the gaps are (terminal vs internal, ends vs middle of the alignment, clustered vs
scattered, shared indel blocks vs private ones) - the kind of information the GO/GE result says matters.
All features are prefixed gp_ and are scale-free (fractions / normalised positions).
"""
import numpy as np
from collections import Counter

NAMES = ["gp_term_gap_frac", "gp_term_gap_per_seq", "gp_seqs_with_term_gap", "gp_internal_gap_cells",
         "gp_internal_opens_norm", "gp_gap_density_ends", "gp_gap_density_middle", "gp_ends_middle_ratio",
         "gp_open_pos_mean", "gp_open_pos_center_dist", "gp_open_pos_std", "gp_shared_block_frac",
         "gp_gapcol_clustering", "gp_max_internal_run_norm"]
GAP = ord("-")


def read_fasta(path):
    seqs, cur = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur)); cur = []
            else:
                cur.append(line)
    if cur:
        seqs.append("".join(cur))
    return seqs


def runs(row):
    """start/end (exclusive) of gap runs in a boolean row"""
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def features(path):
    seqs = read_fasta(path)
    if len(seqs) < 2 or len({len(s) for s in seqs}) != 1:
        return None
    A = np.frombuffer("".join(seqs).encode(), dtype=np.uint8).reshape(len(seqs), -1)
    G = A == GAP
    n, L = G.shape
    total = G.sum()
    term = 0; seqs_term = 0; opens_pos = []; blocks = Counter(); max_int = 0
    for r in G:
        s, e = runs(r)
        t = 0
        for a, b in zip(s, e):
            if a == 0 or b == L:
                t += b - a
            else:
                opens_pos.append(a / L); blocks[(a, b)] += 1; max_int = max(max_int, b - a)
        term += t; seqs_term += t > 0
    internal = total - term
    k = max(1, int(round(0.1 * L)))
    ends = np.r_[0:k, L - k:L]
    mid = np.arange(k, L - k) if L > 2 * k else np.arange(L)
    d_ends = G[:, ends].mean(); d_mid = G[:, mid].mean()
    gapcol = G.any(axis=0)
    neigh = np.zeros(L, bool); neigh[1:] |= gapcol[:-1]; neigh[:-1] |= gapcol[1:]
    op = np.array(opens_pos) if opens_pos else np.array([0.5])
    n_blocks = sum(blocks.values())
    return [term / total if total else 0.0, term / (n * L), seqs_term / n, internal / (n * L),
            len(opens_pos) / (n * L), d_ends, d_mid, d_ends / (d_mid + 1e-6),
            float(op.mean()), float(np.abs(op - 0.5).mean()), float(op.std()),
            sum(c for c in blocks.values() if c > 1) / n_blocks if n_blocks else 0.0,
            (gapcol & neigh).sum() / gapcol.sum() if gapcol.any() else 0.0, max_int / L]
