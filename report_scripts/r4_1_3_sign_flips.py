"""Report 4.1.3 (fourth bullet) + Figure 5.

Result: 30 of 150 features change the sign of their Spearman rho with d_seq between aligners.

Reads: LAB1/csv/Model_D.csv
Writes: results/within_aligner_features/sign_flip_features.csv

Run: python r4_1_3_sign_flips.py            (analysis only, uses the saved runs)
     python r4_1_3_sign_flips.py --retrain  (also repeats the trainings; hours)
"""
from _run import *
run(['within_aligner_features.py'])
run(['within_aligner_features.py', '--dataset', 'balibase'])
