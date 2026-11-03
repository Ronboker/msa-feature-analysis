"""Report 4.5.2 + Table 3 rows 'D_nostruct vs. D', 'D vs. D + our consistency'.

Result: Without the two structure scores the success rate falls by 10 points; our consistency then helps only ranking within MAFFT and BAli-Phy.

Reads: results/paper_metrics/per_batch_balibase_*
Writes: -
Note: In the code the tables without the 2 structure scores are named *_noguid; in the report they are *_nostruct.
Run: python r4_5_2_empirical_structure_and_consistency.py            (analysis only, uses the saved runs)
     python r4_5_2_empirical_structure_and_consistency.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_history.py', 'balibase_d', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_d_noguid', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'balibase_d_cons', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
)
run(['family_bootstrap.py', 'balibase_d_noguid_hist', 'balibase_d_hist'])
run(['family_bootstrap.py', 'balibase_d_hist', 'balibase_d_cons_hist'])
run(['within_aligner_compare.py', 'balibase_d_hist', 'balibase_d_cons_hist'])
