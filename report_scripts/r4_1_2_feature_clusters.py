"""Report 4.1.2 + Figure 2.

Result: Average-linkage clustering, d = 1 - |r|, cut at 0.3: 41 groups (simulated) and 38 (empirical).

Reads: LAB1/csv/the data/*_features_w_aligner_090426.csv
Writes: indel_experiment/cluster_check/clusters_*.csv

Run: python r4_1_2_feature_clusters.py            (analysis only, uses the saved runs)
     python r4_1_2_feature_clusters.py --retrain  (also repeats the trainings; hours)
"""
from _run import *
run(['cluster_check.py', 'orthomam'], cwd=IE / 'cluster_check')
run(['cluster_check.py', 'balibase'], cwd=IE / 'cluster_check')
