"""Submits the unfinished backward-elimination runs to the TAU cluster for one time window (replaces submit_night.sh
and submit_first_night.sh). Run on the cluster login node, in ~/sbfe.

  * the runs start at --start (default 22:00 today, or "now") and stop at --end (default the next 07:00, or a date and
    time such as 2026-12-06T08:00 for a weekend): sbatch --begin, --time, --time-min and --deadline, so a run that
    starts late only gets the time left, and runs that cannot start in time are removed (they are submitted again
    next time);
  * runs that already finished (results/<run>/summary.json) are skipped; the others continue from their last round;
  * at most --max jobs at once (default: idle CPUs / 16), and --nice in run_sbfe.sbatch, so other people's jobs go first;
  * --only "D all" (any "<variant> <aligner>") limits the runs; --check first runs one round of --check-tasks and
    starts the runs only if that check ends without an error (sbatch --dependency=afterok).
Examples:
  python submit_night.py                                        # tonight 22:00-07:00, every unfinished run
  python submit_night.py --start 20:00 --end 8                  # 20:00-08:00
  python submit_night.py --start 20:00 --end 2026-12-06T08:00   # a weekend
  python submit_night.py --start now --only "D all" --check --check-tasks 11,26   # the first night
"""
import argparse
import os
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--start", default="22:00", help='HH:MM today, or "now"')
ap.add_argument("--end", default="7", help="hour of the next morning (e.g. 7), or YYYY-MM-DDTHH:MM")
ap.add_argument("--max", type=int, help="jobs at once (default: idle CPUs / 16)")
ap.add_argument("--only", help='"<variant> <aligner>", e.g. "D all"')
ap.add_argument("--check", action="store_true", help="one round of --check-tasks first; the runs wait for it")
ap.add_argument("--check-tasks", default="11,26", help="tasks.txt lines for the check")
ap.add_argument("--dry-run", action="store_true", help="print the sbatch commands only")
a = ap.parse_args()


def sh(cmd, env=None):
    print("+", " ".join(cmd))
    if a.dry_run:
        return "DRYRUN"
    return subprocess.run(cmd, cwd=HERE, check=True, capture_output=True, text=True, env=env).stdout.strip()


todo = []
for i, line in enumerate((HERE / "tasks.txt").read_text().splitlines(), start=1):
    ds, var, al, seed = line.split()
    if a.only and f"{var} {al}" != a.only:
        continue
    if not (HERE / "results" / f"{ds}_{var}_{al}_seed{seed}" / "summary.json").exists():
        todo.append(i)
if not todo:
    raise SystemExit("all selected runs finished")
(HERE / "logs").mkdir(exist_ok=True)
(HERE / "results").mkdir(exist_ok=True)

now = datetime.now().replace(second=0, microsecond=0)
start = now if a.start == "now" else datetime.combine(now.date(), datetime.strptime(a.start, "%H:%M").time())
if re.fullmatch(r"\d{1,2}", a.end):
    end = datetime.combine(start.date(), datetime.min.time()).replace(hour=int(a.end))
    if end <= start:
        end += timedelta(days=1)
else:
    end = datetime.fromisoformat(a.end)
if (end - start).total_seconds() < 3600:
    raise SystemExit(f"less than 1 hour between {start} and {end} - not submitted")
hours = int((end - start).total_seconds() // 3600)
begin = "now" if a.start == "now" else start.strftime("%Y-%m-%dT%H:%M:%S")
part = re.search(r"--partition=(\S+)", (HERE / "run_sbfe.sbatch").read_text()).group(1)
idle = int(subprocess.run(["sinfo", "-h", "-p", part, "-o", "%C"], capture_output=True, text=True).stdout.split("/")[1]) \
    if not a.dry_run else 1600
mx = a.max or max(1, idle // 16)
window = ["--begin", begin, "--time", f"{hours}:00:00", "--time-min", "00:30:00",
          "--deadline", end.strftime("%Y-%m-%dT%H:%M:%S")]
dep = []
if a.check:
    env = dict(os.environ, EXTRA_ARGS="--max-rounds 1")
    chk = sh(["sbatch", "--parsable", f"--array={a.check_tasks}", "--begin", begin, "--time", "01:30:00",
              "run_sbfe.sbatch"], env=env)
    print(f"check job: {chk} (one round of tasks {a.check_tasks})")
    dep = [f"--dependency=afterok:{chk}"]
print(f"submitting {len(todo)} unfinished runs, at most {mx} at once, {start:%a %H:%M} to {end:%a %d %b %H:%M} "
      f"({hours} h; idle CPUs now: {idle})")
job = sh(["sbatch", "--parsable", f"--array={','.join(map(str, todo))}%{mx}"] + window + dep + ["run_sbfe.sbatch"])
print(f"runs job: {job}")
print(f"follow: squeue -u $USER ; sacct -j {job} --format=JobID%20,State,Elapsed,MaxRSS | grep batch")
