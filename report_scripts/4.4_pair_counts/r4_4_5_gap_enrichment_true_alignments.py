"""Report 4.4.5 check 1 + Table 6 row 1.

Result: In the 294 BAliBASE references gaps face loop residues (P, N, D, G: 1.24-1.31) more and core residues (I, C, M, L, V: 0.62-0.71) less than expected.

Reads: BAliBASE reference alignments
Writes: results/gap_pairs/

Run: python r4_4_5_gap_enrichment_true_alignments.py   (no training needed)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *
run(['gap_enrichment_reference.py'])
