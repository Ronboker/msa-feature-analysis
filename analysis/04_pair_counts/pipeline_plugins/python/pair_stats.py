"""Plug-in for the MSAStats feature pipeline of Serok et al.: the 231 aligned symbol-pair counts of one MSA.

PairStats counts, over all pairs of sequences and all columns, how often each unordered pair of symbols
(20 amino acids and the gap '-') is aligned; it follows the pattern of classes/gaps_stats.py.
Used by the feature pipeline, not run on its own.
"""
# my new_feature(Ron)
# Wraps the column-pair counting logic from lab/my_new_feature.py so it plugs
# into the MSAStats pipeline (see classes/gaps_stats.py for the same pattern).
import sys
from pathlib import Path

_LAB_ROOT = Path(__file__).resolve().parents[2]
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))

import my_new_feature as cpf

from classes.msa_basic_stats import BasicStats

PAIR_KEYS = cpf._all_pair_keys()


class PairStats(BasicStats):
    def __init__(self, code: str, taxa_num: int, msa_length: int):
        super().__init__(code, taxa_num, msa_length, ['code'] + PAIR_KEYS)
        for key in PAIR_KEYS:
            setattr(self, key, 0)

    def calc_pair_counts(self, aln: list[str]) -> None:
        totals = cpf.make_empty_dict()
        n_seqs = len(aln)
        for i in range(n_seqs):
            for j in range(i + 1, n_seqs):
                pair_counts = cpf.count_column_pairs(aln[i], aln[j])
                for key, value in pair_counts.items():
                    totals[key] += value
        for key, value in totals.items():
            setattr(self, key, value)
