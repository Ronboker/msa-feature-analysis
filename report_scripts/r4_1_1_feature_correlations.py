"""Report 4.1.1 + Figures 1a, 1b.

Result: Within families on simulated data, 789 feature pairs have |r| of at least 0.95.

Reads: LAB1/csv/the data/*_features_w_aligner_090426.csv
Writes: indel_experiment/cluster_check/corr_*.csv, clusters_*.csv (and the printed pair counts)

Run: python r4_1_1_feature_correlations.py            (analysis only, uses the saved runs)
     python r4_1_1_feature_correlations.py --retrain  (also repeats the trainings; hours)
"""
from _run import *
run(['cluster_check.py', 'orthomam'], cwd=IE / 'cluster_check')
run(['cluster_check.py', 'balibase'], cwd=IE / 'cluster_check')
