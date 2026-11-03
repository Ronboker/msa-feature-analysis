"""Report 4.4.5 check 3 + Table 6 row 3.

Result: Ridge on B beats B_total only on empirical data (rho +0.0021 [0.0012, 0.0032]).

Reads: LAB1/csv/Model_B*.csv
Writes: results/gap_pairs/ridge_b_vs_btotal_*.txt
Note: Network test (B vs B_total): run_night_b_total.sh, results to be added.
Run: python r4_4_5_ridge_B_vs_Btotal.py            (analysis only, uses the saved runs)
     python r4_4_5_ridge_B_vs_Btotal.py --retrain  (also repeats the trainings; hours)
"""
from _run import *
run(['ridge_b_vs_btotal.py', 'emp'])
run(['ridge_b_vs_btotal.py', 'sim'])
