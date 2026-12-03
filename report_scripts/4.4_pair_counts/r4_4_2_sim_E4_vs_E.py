"""Report 4.4.2 + Table 3 row 'E-NoGapSoP vs. E'.

Result: Removing the 4 gap-only SoP from E lowers the ranking (-0.0029, t = -4.78, 0/10).

Reads: results/*_fair.json
Writes: -

Run: python r4_4_2_sim_E4_vs_E.py            (analysis only, uses the saved runs)
     python r4_4_2_sim_E4_vs_E.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_fair.py', 'model_d_subst2pairs', '--config', 'model2', '--n', '5'],
    ['run_fair.py', 'model_d_subst2pairs', '--config', 'model2', '--seeds', '5,6,7,8,9'],
    ['run_fair.py', 'model_d_unw2pairs', '--config', 'model2', '--n', '5'],
    ['run_fair.py', 'model_d_unw2pairs', '--config', 'model2', '--seeds', '5,6,7,8,9'],
)
run(['compare_10seeds.py', 'model_d_subst2pairs', 'model_d_unw2pairs'])
