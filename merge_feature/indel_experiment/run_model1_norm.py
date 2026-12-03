"""Model 1 with the pair counts normalized in different ways (report Section 3.3, Ksenia's question; replaces
run_model1_norm.sh): raw counts / MSA length (pairlen), / number of sequence pairs (pairseq), / all pairs (pairnorm),
and model D, 10 seeds each, then the comparison table of compare_variants.py.
Usage (in this folder): python run_model1_norm.py [--seeds 12345,1,2,3,4,5,6,7,8,9]
"""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="12345,1,2,3,4,5,6,7,8,9")
a = ap.parse_args()
for v in ["model_e_pairlen", "model_e_pairseq", "model_e_pairnorm", "model_d"]:
    print(f"=== {v}  {datetime.now():%F %T} ===", flush=True)
    r = subprocess.run([sys.executable, "run_history.py", v, "--config", "model1", "--seeds", a.seeds], cwd=HERE)
    if r.returncode:
        print(f"!!! {v} failed", flush=True)
print(f"=== done {datetime.now():%F %T} ===", flush=True)
subprocess.run([sys.executable, "compare_variants.py", "--config", "model1"], cwd=HERE)
