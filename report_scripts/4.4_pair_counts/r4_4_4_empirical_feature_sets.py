"""Report 4.4.4 + Table 3 empirical rows + Figure 8b.

Result: Empirical: the 12 are not needed, the 210 counts hurt, the 21 gap pairs are enough (B at least as good as D, which beats A); C_gap21 picks as well as D.

Reads: results/paper_metrics/per_batch_balibase_*
Writes: results/bootstrap/balibase_*.txt

Run: python r4_4_4_empirical_feature_sets.py            (analysis only, uses the saved runs)
     python r4_4_4_empirical_feature_sets.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_history.py', 'balibase_a', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_b', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_b_noguid', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_c_gap21', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_c_gap21_noguid', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_d', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_d_m12', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_d_noguid', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_e_gap21', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_e', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
)
run(['family_bootstrap.py', 'balibase_d_hist', 'balibase_d_m12_hist'])
run(['family_bootstrap.py', 'balibase_d_hist', 'balibase_e_hist'])
run(['family_bootstrap.py', 'balibase_d_hist', 'balibase_a_hist'])
run(['family_bootstrap.py', 'balibase_a_hist', 'balibase_b_hist'])
run(['family_bootstrap.py', 'balibase_d_hist', 'balibase_b_hist'])
run(['family_bootstrap.py', 'balibase_d_hist', 'balibase_e_gap21_hist'])
run(['family_bootstrap.py', 'balibase_d_hist', 'balibase_c_gap21_hist'])
run(['family_bootstrap.py', 'balibase_b_hist', 'balibase_c_gap21_hist'])
run(['family_bootstrap.py', 'balibase_d_noguid_hist', 'balibase_b_noguid_hist'])
run(['family_bootstrap.py', 'balibase_d_noguid_hist', 'balibase_c_gap21_noguid_hist'])
run(['within_aligner_compare.py', 'balibase_d_hist', 'balibase_d_m12_hist'])
run(['within_aligner_compare.py', 'balibase_d_hist', 'balibase_e_hist'])
run(['within_aligner_compare.py', 'balibase_d_hist', 'balibase_a_hist'])
