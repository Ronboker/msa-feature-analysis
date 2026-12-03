"""Prepares a fresh clone of the repository (replaces setup.sh). Run once, from anywhere: python setup_project.py

1. copies the analysis scripts of parts 1-2 next to the model code (they are written to run from
   model/sp_alternative/results_analyzer);
2. makes the links the scripts use: sp_alternative -> model/sp_alternative,
   merge_feature/indel_experiment/models -> ../csv/saved_runs (the saved predictions of every trained model, which come
   with the data), and ../the data -> csv/the data (some scripts read the original tables there);
3. prints the PYTHONPATH line and the command that builds the C++ feature tool.
Existing links and files are left as they are. On Windows, links need developer mode or an administrator shell.
"""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAB1 = ROOT.parent


def link(target, name):
    """name -> target (target relative to name's folder, as in setup.sh), only if name does not exist yet"""
    name = Path(name)
    if name.exists() or name.is_symlink():
        print("exists:", name.relative_to(LAB1))
        return
    if not (name.parent / target).exists():
        print("skipped (target missing):", name.relative_to(LAB1), "->", target)
        return
    os.symlink(target, name, target_is_directory=True)
    print("link:", name.relative_to(LAB1), "->", target)


analyzer = ROOT / "model" / "sp_alternative" / "results_analyzer"
for folder in ["01_eda_overlap_aligner", "02_feature_selection"]:
    for f in (ROOT / "analysis" / folder).glob("*.py"):
        shutil.copy2(f, analyzer / f.name)
print("copied the scripts of analysis/01_eda_overlap_aligner and 02_feature_selection to", analyzer.relative_to(ROOT))
link("model/sp_alternative", ROOT / "sp_alternative")
link("../../../csv/saved_runs", ROOT / "merge_feature" / "indel_experiment" / "models")
link("csv/the data", LAB1 / "the data")
print("\nDone.")
print(f'Python scripts:  export PYTHONPATH="{ROOT / "model" / "sp_alternative"}:$PYTHONPATH"')
print("C++ tool:        cmake -S model/sp_alternative_cpp/sp_alternative_cpp -B build && cmake --build build")
