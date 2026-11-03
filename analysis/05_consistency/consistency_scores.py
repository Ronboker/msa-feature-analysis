"""
GUIDANCE-type consistency scores for alternative MSAs (report 3.2.3).

For one family x one aligner (~400 alternative MSAs of the same sequences), every MSA gets:
  cons_respair     - mean, over all residue pairs it aligns (residue k of seq i opposite residue l of seq j),
                     of the fraction of the other alternatives that align the same pair  (GUIDANCE-style
                     residue-pair score; for BAli-Phy MCMC samples = posterior probability of the pair)
  cons_respair_gap - same, but also counting "residue k of seq i opposite a GAP in seq j" as an event
  cons_column      - mean, over its columns, of the fraction of the other alternatives that contain exactly
                     the same column (same residues of the same sequences)
Higher = the MSA agrees more with the rest of the ensemble.
Pure numpy, no server access here (the caller supplies local FASTA files).
"""
from collections import Counter

import numpy as np


def read_fasta(path):
    seqs, name = {}, None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].split()[0]
                seqs[name] = []
            else:
                seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def residue_matrix(seqs, names):
    """nseq x ncol matrix of residue indices (0,1,2.. along the ungapped sequence), -1 for gaps"""
    rows = []
    for n in names:
        s = np.frombuffer(seqs[n].encode(), dtype=np.uint8)
        is_res = (s != ord("-")) & (s != ord("."))
        idx = np.cumsum(is_res) - 1
        rows.append(np.where(is_res, idx, -1))
    return np.array(rows, dtype=np.int32)


def family_scores(msas):
    """msas: list of dicts name -> aligned sequence (same sequences in every MSA).
    Returns (n_msas x 3) array: cons_respair, cons_respair_gap, cons_column."""
    names = sorted(msas[0])
    if any(sorted(m) != names for m in msas):
        raise ValueError("not all MSAs have the same sequence names")
    R = [residue_matrix(m, names) for m in msas]
    M, n = len(R), len(names)
    lens = R[0].max(axis=1) + 1
    for r in R:
        if not np.array_equal(r.max(axis=1) + 1, lens):
            raise ValueError("ungapped sequence lengths differ between MSAs")
    Lmax = int(lens.max())
    rp_sum, rp_cnt = np.zeros(M), np.zeros(M)
    rg_sum, rg_cnt = np.zeros(M), np.zeros(M)
    jj = np.arange(n)
    for i in range(n):
        # P[m, k, j] = residue of seq j opposite residue k of seq i in MSA m (-1 = gap)
        P = np.stack([r[:, r[i] >= 0].T for r in R])                  # M x len_i x n
        k = np.arange(P.shape[1])[None, :, None]
        key = ((k * n + jj[None, None, :]) * (Lmax + 1) + (P + 1)).ravel()
        cnt = np.bincount(key, minlength=int(key.max()) + 1)[key].reshape(P.shape)
        agree = (cnt - 1) / max(M - 1, 1)                               # fraction of the other MSAs
        not_self = (jj != i)[None, None, :]
        res = (P >= 0) & not_self
        rp_sum += (agree * res).sum(axis=(1, 2))
        rp_cnt += res.sum(axis=(1, 2))
        rg_sum += (agree * not_self).sum(axis=(1, 2))
        rg_cnt += (n - 1) * P.shape[1]
    col_keys = [[r[:, c].tobytes() for c in range(r.shape[1]) if (r[:, c] >= 0).any()] for r in R]
    counts = Counter(c for ks in col_keys for c in set(ks))
    col = np.array([np.mean([(counts[c] - 1) / max(M - 1, 1) for c in ks]) for ks in col_keys])
    return np.column_stack([rp_sum / np.maximum(rp_cnt, 1), rg_sum / np.maximum(rg_cnt, 1), col])
