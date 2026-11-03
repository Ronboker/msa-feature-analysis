"""Report Figures 1-11.

Result: Re-draws the report figures from the saved results.

Reads: saved results (see report/paper_figures/make_*.py)
Writes: report_scripts/results/figures/

Run: python figures_all.py            (analysis only, uses the saved runs)
     python figures_all.py --retrain  (also repeats the trainings; hours)
"""
from _run import *

# The figure scripts were written when they sat in lab/paper_figures and the experiments in LAB1/merge_feature.
# Here they are run with today's paths, without changing the original files.
import os, runpy
FIG = LAB1.parent / "report" / "paper_figures"
OUTD = HERE / "results" / "figures"; OUTD.mkdir(parents=True, exist_ok=True)
for script in ["make_figures.py", "make_fig01_named.py", "make_fig01b.py", "make_fig_v3.py"]:
    src = (FIG / script).read_text()
    src = src.replace('L = "../"', f'L = "{LAB1.parent}/"').replace("LAB1/merge_feature/", "LAB1/msa-feature-analysis/merge_feature/") \
             .replace('"csv/the data', '"LAB1/csv/the data').replace("csv/the data", "LAB1/csv/the data").replace("LAB1/LAB1/", "LAB1/")
    os.chdir(OUTD); print("running", script)
    try:
        exec(compile(src, script, "exec"), {"__name__": "__main__"})
    except Exception as e:
        print("  !!", script, "failed:", e)
print("figures in", OUTD)
