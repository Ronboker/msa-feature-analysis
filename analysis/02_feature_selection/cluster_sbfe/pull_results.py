"""Copies the cluster results and logs to this computer (results/, logs/ next to this file), then averages over the
seeds with aggregate_sbfe.py (replaces pull_results.sh). Only copies from the server; never deletes or writes there.

Needs the VPN and an SSH master connection, so the password is asked only once per session:
  ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il
Usage (Mac terminal):
  python pull_results.py              once (e.g. every morning)
  python pull_results.py --every 60   again every 60 minutes, until stopped (Ctrl+C)
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--host", default="ronboker1@slurmlogin.tau.ac.il")
ap.add_argument("--remote", default="~/sbfe")
ap.add_argument("--every", type=int, default=0, help="minutes between copies (0 = once)")
a = ap.parse_args()
ssh = f"ssh -o ControlPath={Path.home()}/.ssh/cm_%r@%h_%p -o BatchMode=yes"
while True:
    print(f"=== {datetime.now():%F %T} copying results from the cluster", flush=True)
    ok = all(subprocess.run(["rsync", "-a", "-e", ssh, f"{a.host}:{a.remote}/{d}/", f"{HERE / d}/"]).returncode == 0
             for d in ("results", "logs"))
    if ok:
        res = HERE / "results"
        print(f"runs: {sum(1 for p in res.iterdir() if p.is_dir())} started, "
              f"{len(list(res.glob('*/summary.json')))} finished")
        (HERE / "aggregate").mkdir(exist_ok=True)
        out = subprocess.run([sys.executable, "aggregate_sbfe.py"], cwd=HERE, capture_output=True, text=True)
        (HERE / "aggregate" / "last_summary.txt").write_text(out.stdout + out.stderr)
        print("\n".join((out.stdout + out.stderr).splitlines()[-25:]))
    else:
        print("copy failed (VPN off, or no SSH master - see the top of this file)")
    if not a.every:
        break
    time.sleep(a.every * 60)
