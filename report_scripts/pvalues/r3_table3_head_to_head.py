"""Report Table 3, columns 'X closer' / 'Y closer' / 'X - Y [95% CI]' (Tal's comment, 3 Dec 2026).

Result: % of test MSA-batches in which the MSA chosen by X has the lower d_seq than the one chosen by Y, and the
opposite (rest = ties), mean of 10 paired seeds; paired t over seeds, BH over the 24 comparisons.

Reads: merge_feature/indel_experiment/results/paper_metrics/per_batch_<tag>_seed<s>.csv
Writes: report_scripts/pvalues/head2head_table3.csv

Run: python r3_table3_head_to_head.py
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

run(['head2head.py'], cwd=HERE / "pvalues")
