"""Report 4.2 + Table S2 (Tal's comment: list of the retained features).

Result: the 73 (simulated) and 59 (empirical) features left at the best round of Fig. 8, and the 20 left at k = 20.
One elimination run (split seed 1234); validate_feature_sets.py retrained the best rounds on 5 splits (same accuracy).

Reads: results/02_feature_selection/sbfe_full/seed_1234/*/sbfe_full_history.csv, LAB1/csv/Model_D.csv (header)
Writes: results/02_feature_selection/sbfe_full/seed_1234/*/retained_*_<k>.txt

Run: python r4_2_retained_features.py
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

run(['retained_features.py'], cwd=ROOT / "analysis" / "02_feature_selection")
