"""Report 4.4.5 check 2 + Table 6 row 2.

Result: Within a family, more gaps facing core residues mean a worse MSA, only on empirical data.

Reads: LAB1/csv (pair counts)
Writes: results/gap_pairs/gap_pair_composition*.txt

Run: python r4_4_5_gap_pairs_vs_dseq.py            (analysis only, uses the saved runs)
     python r4_4_5_gap_pairs_vs_dseq.py --retrain  (also repeats the trainings; hours)
"""
from _run import *
run(['gap_pair_composition.py'])
run(['gap_pair_composition_wa.py'])
