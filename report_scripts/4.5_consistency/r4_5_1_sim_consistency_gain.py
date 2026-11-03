"""Report 4.5.1 + Table 3 rows 'D vs. D + consistency', 'E + consistency' + Figure 9.

Result: Simulated: success rate 82.5% to 86.0%, chosen d_seq 0.0320 to 0.0308, within-BAli-Phy rho 0.50 to 0.62.

Reads: results/paper_metrics/per_batch_*
Writes: results/bootstrap/

Run: python r4_5_1_sim_consistency_gain.py            (analysis only, uses the saved runs)
     python r4_5_1_sim_consistency_gain.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_history.py', 'model_d', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_e_cons', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
)
run(['family_bootstrap.py', 'model_d_hist', 'model_d_cons_hist'])
run(['family_bootstrap.py', 'model_d_cons_hist', 'model_e_cons_hist'])
run(['eval_baliphy.py', 'model_d_hist', 'model_d_cons_hist'])
run(['paper_metrics.py', '--compare', 'model_d_hist', 'model_d_cons_hist'])
