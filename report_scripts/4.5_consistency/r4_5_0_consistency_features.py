"""Report 3.2.3 + 4.5 (building the consistency features).

Result: cons_respair, cons_respair_gap, cons_column; cons_respair equals the GUIDANCE score on default MAFFT/PRANK MSAs (Pearson 1.0000).

Reads: the alternative MSAs (via consistency_scores.py)
Writes: LAB1/csv/consistency/*_cons.csv

Run: python r4_5_0_consistency_features.py            (analysis only, uses the saved runs)
     python r4_5_0_consistency_features.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['build_consistency_csv.py'],
    ['build_consistency_csv.py', '--dataset', 'balibase'],
    cwd=CONS,
)
run(['consistency_evaluate.py'], cwd=CONS)
run(['consistency_evaluate.py', '--dataset', 'balibase'], cwd=CONS)
