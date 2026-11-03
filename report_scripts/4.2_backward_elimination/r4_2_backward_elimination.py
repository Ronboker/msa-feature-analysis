"""Report 4.2 + Figure 6.

Result: Backward elimination keeps full accuracy down to about 20 features; best points 73 (simulated) and 59 (empirical) features.

Reads: results/02_feature_selection/sbfe_full/seed_1234/*/sbfe_full_history.csv (saved runs)
Writes (--retrain): sp_alternative/results_analyzer/ablation_output/sbfe_full/seed_1234/*/ (from LAB1/csv/the data/*)
Note: This script trains many models (hours). Without --retrain the saved history files are printed instead.
Run: python r4_2_backward_elimination.py            (analysis only, uses the saved runs)
     python r4_2_backward_elimination.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

import pandas as pd
if RETRAIN:
    run(["sequential_elimination_full.py"], cwd=SPA / "results_analyzer")
    HIST = SPA / "results_analyzer" / "ablation_output" / "sbfe_full" / "seed_1234"
else:
    HIST = ROOT / "results" / "02_feature_selection" / "sbfe_full" / "seed_1234"   # the saved runs
for ds in ["ORTHOMAM_MODEL2", "BALIBASE_MODEL2"]:
    h = pd.read_csv(HIST / ds / "sbfe_full_history.csv")
    print(ds)
    print(h.to_string(max_rows=12))
