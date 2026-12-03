"""Paths, colours and plot style shared by the figure scripts in this folder."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent              # .../msa-feature-analysis/report_scripts/figures
ROOT = HERE.parents[1]                              # .../msa-feature-analysis
LAB1 = ROOT.parent                                  # .../LAB1 (csv/ with the feature tables)
CLUSTER_CHECK = ROOT / "merge_feature" / "indel_experiment" / "cluster_check"   # cluster_check.py outputs
IE_RESULTS = ROOT / "merge_feature" / "indel_experiment" / "results"
FEATURE_IMPORTANCE = ROOT / "results" / "01_eda_overlap_aligner"
SBFE = ROOT / "results" / "02_feature_selection" / "sbfe_full" / "seed_1234"
THE_DATA = LAB1 / "csv" / "the data"

GREY, BLUE, LIGHT, DARK = "#9AA0A6", "#2E5F99", "#D5DAE1", "#3C4043"
AL = ["MAFFT", "PRANK", "Muscle5", "BAli-Phy"]


def use_report_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": DARK, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
                         "axes.titleweight": "bold", "axes.titlesize": 11})


def save(fig, name):
    """save into the current folder (figures_all.py runs the scripts inside report_scripts/results/figures/)"""
    fig.tight_layout()
    fig.savefig(name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)
