"""Report 4.4.1 + Table 3 row 'E vs. D' + Figure 8a.

Result: With the 231 pair counts (E), E and D are equivalent (TOST).

Reads: results/*_fair.json, results/paper_metrics/per_batch_*
Writes: results/equivalence/equivalence_tests.txt

Run: python r4_4_1_sim_E_vs_D.py            (analysis only, uses the saved runs)
     python r4_4_1_sim_E_vs_D.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_fair.py', 'model_d', '--config', 'model2', '--n', '5'],
    ['run_fair.py', 'model_d', '--config', 'model2', '--seeds', '5,6,7,8,9'],
    ['run_fair.py', 'model_d_subst2pairs', '--config', 'model2', '--n', '5'],
    ['run_fair.py', 'model_d_subst2pairs', '--config', 'model2', '--seeds', '5,6,7,8,9'],
)
run(['compare_10seeds.py', 'model_d', 'model_d_subst2pairs'])
run(['paper_metrics.py', '--compare', 'model_d', 'model_d_subst2pairs'])
run(['equivalence_tests.py'])
