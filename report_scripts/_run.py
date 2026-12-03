"""Helper for the report_scripts/*.py files.

Every report_scripts file reproduces one result of the report. By default it only re-runs the
analysis step, which reads the saved training outputs in merge_feature/indel_experiment/results/
(no training, minutes). With --retrain it first runs the trainings listed in the file
(Model 2 trainings take hours; run them one at a time, in the conda env dl_model_env).

Code used by all trainings: sp_alternative = the code of Serok et al. 2026 with our fixes
(model/sp_alternative, see model/CHANGES.md).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # .../msa-feature-analysis/report_scripts
ROOT = HERE.parent                                      # .../msa-feature-analysis
IE = ROOT / "merge_feature" / "indel_experiment"         # experiment scripts and saved results
LAB1 = ROOT.parent                                      # .../LAB1 (csv/, the data/)
SPA = ROOT / "sp_alternative"                            # corrected model code (link made by setup_project.py)
RIDGE = ROOT / "analysis" / "03_linear_models"
CONS = ROOT / "analysis" / "05_consistency"            # consistency features
WA = ROOT / "analysis" / "06_within_aligner"             # within-aligner analysis scripts
RETRAIN = "--retrain" in sys.argv
PY = sys.executable


def run(args, cwd=IE):
    """Run one python script (args[0]) with its arguments in folder cwd.
    A script that is not in cwd but is in analysis/06_within_aligner/ is taken from there
    (it still runs in cwd, so its outputs go to merge_feature/indel_experiment/results/)."""
    args = list(args)
    if not (Path(cwd) / str(args[0])).exists() and (WA / str(args[0])).exists():
        args[0] = WA / str(args[0])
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
