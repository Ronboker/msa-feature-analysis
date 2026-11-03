"""Report 4.1.3 (second bullet) + Figure 4a.

Result: The aligner explains 54% of the variation in the true d_seq but 81-83% of Model 2's predictions (eta squared).

Reads: saved Model 2 test predictions (results/)
Writes: results/aligner/, results/aligner_balibase/

Run: python r4_1_3_aligner_eta2.py            (analysis only, uses the saved runs)
     python r4_1_3_aligner_eta2.py --retrain  (also repeats the trainings; hours)
"""
from _run import *
run(['aligner_analysis.py'])
run(['aligner_analysis.py', '--dataset', 'balibase'])
