"""Report 4.3.3 (How much / How we checked it).

Result: Overfitting gap (train minus validation Pearson) 0.003 for D, 0.010 for E, up to 0.015 for C; Optuna, learning curve and random forest do not close it.

Reads: results/*_hist.json, *_rf.json
Writes: results/overfitting_summary.csv, rf_summary.csv, learning_curve.csv

Run: python r4_3_3_overfitting_gap.py            (analysis only, uses the saved runs)
     python r4_3_3_overfitting_gap.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_history.py', 'model_d', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_subst2pairs', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_c', '--seeds', '12345,1,2'],
    ['run_optuna.py', 'model_d', '--trials', '25'],
    ['run_rf.py', 'model_d', '--seeds', '12345,1,2'],
    ['run_rf.py', 'model_a', '--seeds', '12345,1,2'],
)
run(['analyze_history.py'])
run(['summarize_rf.py'])
run(['learning_curve.py'])
