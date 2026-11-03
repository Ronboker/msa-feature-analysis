"""Report 4.3.3 (How we handled it) + Table 3 row E-LearnedSoP.

Result: E-LearnedSoP: success 84.4% vs 82.5%, chosen d_seq -0.0001 [-0.0005, 0.0003], overfitting gap 0.0100 to 0.0044.

Reads: results/paper_metrics/per_batch_*
Writes: results/bootstrap/model_d_hist__model_e_learned_hist.txt

Run: python r4_3_3_e_learnedsop.py            (analysis only, uses the saved runs)
     python r4_3_3_e_learnedsop.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_history.py', 'model_d', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_e_learned', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
)
run(['paper_metrics.py', '--compare', 'model_d_hist', 'model_e_learned_hist'])
run(['family_bootstrap.py', 'model_d_hist', 'model_e_learned_hist'])
run(['analyze_history.py'])
