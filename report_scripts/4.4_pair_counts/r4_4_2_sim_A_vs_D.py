"""Report 4.4.2 + Table 3 row 'A vs. D'.

Result: A (all SoP but the 4 gap-only, plus the counts) ranks worse than D (-0.0125).

Reads: results/*_fair.json
Writes: -

Run: python r4_4_2_sim_A_vs_D.py            (analysis only, uses the saved runs)
     python r4_4_2_sim_A_vs_D.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_fair.py', 'model_d', '--config', 'model2', '--n', '5'],
    ['run_fair.py', 'model_d', '--config', 'model2', '--seeds', '5,6,7,8,9'],
    ['run_fair.py', 'model_a', '--config', 'model2', '--n', '5'],
    ['run_fair.py', 'model_a', '--config', 'model2', '--seeds', '5,6,7,8,9'],
)
run(['compare_10seeds.py', 'model_d', 'model_a'])
