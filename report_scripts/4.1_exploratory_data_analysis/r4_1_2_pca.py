"""Report 3.1 (submitted report; draft 4.1.2): PCA of the Model D features.

Result: 15 (simulated) and 16 (empirical) principal components explain 90% of the variance, consistent with the
~40 feature groups of the clustering.

Reads: LAB1/csv (feature tables, 60 random MSAs per MSA-batch)
Writes: analysis/01_eda_overlap_aligner/results/pca_<dataset>.txt and .png

Run: python r4_1_2_pca.py   (no training needed)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *
for ds in ["orthomam", "balibase"]:
    run(["pca_check.py", "--dataset", ds], cwd=ROOT / "analysis" / "01_eda_overlap_aligner")
