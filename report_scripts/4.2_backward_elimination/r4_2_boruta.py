"""Report 3.2 (submitted report; draft 4.2): Boruta, a second feature-selection test.

Result: Boruta retains nearly all features (141 of 153 simulated, 147 of 153 empirical, q < 0.05; with the
Bonferroni rule of boruta_check.py 139 and 146). The BH counts are computed by pvalues/other_pvalues.py, run at the end.

Reads: LAB1/csv (feature tables, 60 random MSAs per MSA-batch)
Writes: analysis/02_feature_selection/results/boruta_<dataset>.txt and boruta_<dataset>_features.csv

Run: python r4_2_boruta.py   (no training of networks; random forests, about an hour per dataset)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *
for ds in ["orthomam", "balibase"]:
    run(["boruta_check.py", "--dataset", ds], cwd=ROOT / "analysis" / "02_feature_selection")
run(["other_pvalues.py"], cwd=HERE / "pvalues")
