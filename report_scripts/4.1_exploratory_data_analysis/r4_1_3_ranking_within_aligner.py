"""Report 4.1.3 (third bullet) + Table 4 (upper rows) + Figure 4b.

Result: Within BAli-Phy, Model 2 reached rho = 0.489, SoP 0.403; best single feature, Model 1 and Ridge per aligner.

Reads: saved predictions + LAB1/csv
Writes: results/within_aligner*/

Run: python r4_1_3_ranking_within_aligner.py   (no training needed)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *
run(['sop_within_aligner.py'])
run(['within_aligner_features.py'])
run(['within_aligner_compare.py', 'model_d_hist', 'model_d_wa_hist'])
