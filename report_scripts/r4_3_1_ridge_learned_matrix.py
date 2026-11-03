"""Report 4.3.1 + Figure 7a.

Result: Ridge: learned 210 weights rho 0.861, BLOSUM62 0.862, identity 0.848, none 0.795; learned vs BLOSUM62 r = 0.33.

Reads: LAB1/csv/merged_features_ordered.csv
Writes: report_scripts/results/ridge_matrix/ (the originals in analysis/03_linear_models/ are not touched)

Run: python r4_3_1_ridge_learned_matrix.py            (analysis only, uses the saved runs)
     python r4_3_1_ridge_learned_matrix.py --retrain  (also repeats the trainings; hours)
"""
from _run import *
ROUT = HERE / 'results' / 'ridge_matrix'; ROUT.mkdir(parents=True, exist_ok=True)
SRC = LAB1 / 'csv' / 'merged_features_ordered.csv'
run([RIDGE / 'ridge_matrix.py', SRC], cwd=ROUT)
run([RIDGE / 'ridge_path.py', SRC], cwd=ROUT)
run([RIDGE / 'aa_groups_test.py'], cwd=ROUT)
