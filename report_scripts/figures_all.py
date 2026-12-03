"""Report Figures 1-11.

Result: Re-draws the report figures from the saved results (scripts in report_scripts/figures/).

Reads: saved results (cluster_check outputs, results/, LAB1/csv/the data)
Writes: report_scripts/results/figures/

Run: python figures_all.py   (no training needed)
"""
from _run import *

FIGS = HERE / "figures"
OUTD = HERE / "results" / "figures"
OUTD.mkdir(parents=True, exist_ok=True)
for script in ["make_figures.py", "make_fig01_named.py", "make_fig01b.py", "make_fig_v3.py", "make_fig13_all_aligners.py", "make_fig09_feature_sets.py"]:
    run([FIGS / script], cwd=OUTD)
print("figures in", OUTD)
