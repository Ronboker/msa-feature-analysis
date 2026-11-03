"""Report 4.3.2 + Figure 7b.

Result: LASSO: with 72 of the 233 inputs rho is 0.861 (best 0.862).

Reads: LAB1/csv/merged_features_ordered.csv
Writes: report_scripts/results/ridge_matrix/ (the originals in analysis/03_linear_models/ are not touched)

Run: python r4_3_2_lasso.py            (analysis only, uses the saved runs)
     python r4_3_2_lasso.py --retrain  (also repeats the trainings; hours)
"""
from _run import *
ROUT = HERE / 'results' / 'ridge_matrix'; ROUT.mkdir(parents=True, exist_ok=True)
SRC = LAB1 / 'csv' / 'merged_features_ordered.csv'
run([RIDGE / 'ridge_matrix.py', SRC], cwd=ROUT)
run([RIDGE / 'lasso_matrix.py', SRC], cwd=ROUT)
