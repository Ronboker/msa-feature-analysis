"""Helper for the report_scripts/*.py files.

By default only re-runs analysis on saved results (minutes).
With --retrain, also repeats the trainings (hours).

Model code: sp_alternative_fixed/ in this repo (Nimrod's code + our fixes).
"""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # .../msa-feature-analysis/report_scripts
ROOT = HERE.parent                                      # .../msa-feature-analysis
IE = ROOT / "merge_feature" / "indel_experiment"
LAB1 = ROOT.parent                                      # older Mac layout: .../LAB1 (csv/)
RIDGE = ROOT / "analysis" / "03_linear_models"
CONS = ROOT / "merge_feature" / "consistency"
RETRAIN = "--retrain" in sys.argv
PY = sys.executable

# Prefer the fixed tree shipped in this repo; fall back to old local layouts.
SPA = ROOT / "sp_alternative_fixed"
if not (SPA / "dl_model").is_dir():
    SPA = ROOT / "sp_alternative"
if not (SPA / "dl_model").is_dir():
    SPA = LAB1 / "sp_alternative"


def run(args, cwd=IE):
    """Run one python script (args[0]) with its arguments in folder cwd."""
    print(f"\n$ (cd {cwd.name}) python {' '.join(map(str, args))}", flush=True)
    subprocess.run([PY, *map(str, args)], cwd=cwd, check=True)


def train(*commands, cwd=IE):
    """Trainings behind the result. Run only with --retrain (they skip seeds that are already done)."""
    if not RETRAIN:
        print("(saved runs are used; add --retrain to train again:)")
        for c in commands:
            print("   python " + " ".join(map(str, c)))
        return
    for c in commands:
        run(c, cwd)
