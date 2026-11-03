"""Report 4.6 (steps 1-3) + Table 4 steps 1-3 + Figure 10.

Result: Steps 1 and 2 improve rho in all four aligners, step 3 (consistency) in all but Muscle; BAli-Phy rho 0.50 to 0.66.

Reads: results/*_wa_*_hist.json, per_batch files
Writes: results/within_aligner/

Run: python r4_6_0_steps1to3_within_aligner.py            (analysis only, uses the saved runs)
     python r4_6_0_steps1to3_within_aligner.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_history.py', 'model_d', '--within-aligner', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d', '--within-aligner', '--aligner-onehot', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'mafft', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'prank', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'muscle', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'baliphy', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
)
run(['within_aligner_compare.py', 'model_d_hist', 'model_d_wa_hist'])
run(['within_aligner_compare.py', 'model_d_wa_hist', 'model_d_wa_oh_hist'])
run(['within_aligner_compare.py', 'model_d_wa_hist', 'model_d_cons_wa_hist'])
