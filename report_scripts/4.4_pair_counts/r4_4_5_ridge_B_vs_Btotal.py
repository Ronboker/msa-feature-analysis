"""Report 4.4.5 check 3 + Table 6 row 3.

Result: Ridge on B beats B_total only on empirical data (rho +0.0021 [0.0012, 0.0032]);
the network agrees (per-batch Pearson +0.0104 on empirical data).

Reads: LAB1/csv/Model_B*.csv, LAB1/csv/balibase/BAliBASE_Model_B*.csv (built by build_b_total.py)
Writes: results/gap_pairs/ridge_b_vs_btotal_*.txt, results/bootstrap/*b_total*, results/within_aligner/*b_total*

Run: python r4_4_5_ridge_B_vs_Btotal.py            (analysis only, uses the saved runs)
     python r4_4_5_ridge_B_vs_Btotal.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

SEEDS = '12345,1,2,3,4,5,6,7,8,9'
train(
    ['run_history.py', 'balibase_b', '--seeds', SEEDS],
    ['run_history.py', 'balibase_b_total', '--seeds', SEEDS],
    ['run_history.py', 'model_b', '--seeds', SEEDS],
    ['run_history.py', 'model_b_total', '--seeds', SEEDS],
)
# linear test (no network)
run(['ridge_b_vs_btotal.py', 'emp'])
run(['ridge_b_vs_btotal.py', 'sim'])
# the same question with the network (Model 2)
run(['paper_metrics.py', '--compare', 'balibase_b_hist', 'balibase_b_total_hist'])
run(['paper_metrics.py', '--compare', 'model_b_hist', 'model_b_total_hist'])
run(['family_bootstrap.py', 'balibase_b_hist', 'balibase_b_total_hist'])
run(['family_bootstrap.py', 'model_b_hist', 'model_b_total_hist'])
run(['within_aligner_compare.py', 'balibase_b_hist', 'balibase_b_total_hist'])
run(['within_aligner_compare.py', 'model_b_hist', 'model_b_total_hist'])
