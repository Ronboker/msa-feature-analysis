"""Report 4.4.1 + Table 3 row 'D-NoSubSoP vs. D'.

Result: Without the 12 substitution SoP the chosen MSA is worse in 10/10 seeds (t = 4.98).

Reads: results/model_d*_fair.json
Writes: results/paper_metrics/compare_model_d__model_d_nosubst.csv

Run: python r4_4_1_sim_D12_vs_D.py            (analysis only, uses the saved runs)
     python r4_4_1_sim_D12_vs_D.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_fair.py', 'model_d', '--config', 'model2', '--n', '5'],
    ['run_fair.py', 'model_d', '--config', 'model2', '--seeds', '5,6,7,8,9'],
    ['run_fair.py', 'model_d_nosubst', '--config', 'model2', '--n', '5'],
    ['run_fair.py', 'model_d_nosubst', '--config', 'model2', '--seeds', '5,6,7,8,9'],
)
run(['compare_10seeds.py', 'model_d', 'model_d_nosubst'])
run(['paper_metrics.py', '--compare', 'model_d', 'model_d_nosubst'])
