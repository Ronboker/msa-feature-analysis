"""Helper for the report_scripts/*.py files (new file, 31 Oct 2026).

Every report_scripts file reproduces ONE result of the report. By default it only re-runs the
analysis step, which reads the saved training outputs in merge_feature/indel_experiment/results/
(no training, minutes). With --retrain it first runs the trainings listed in the file
(Model 2 trainings take hours; run on the Mac, conda env dl_model_env, one at a time).

Code used by all trainings: LAB1/sp_alternative = the code of Serok et al. 2026 with our fixes
(see report_scripts/INDEX.md, "Which code is the correct one").
"""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # .../msa-feature-analysis/report_scripts
ROOT = HERE.parent                                      # .../msa-feature-analysis
IE = ROOT / "merge_feature" / "indel_experiment"         # experiment scripts and saved results
LAB1 = ROOT.parent                                      # .../LAB1 (csv/, sp_alternative/)
SPA = LAB1 / "sp_alternative"                            # corrected model code
RIDGE = ROOT / "ridge_matrix"
CONS = ROOT / "merge_feature" / "consistency"
RETRAIN = "--retrain" in sys.argv
PY = sys.executable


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
