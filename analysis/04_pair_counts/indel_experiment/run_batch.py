"""Thin batch recipes for the analysis/ mirror of indel_experiment.

Report / full experiments live under merge_feature/indel_experiment/.
These three recipes match the old run_all_fair.sh / run_all_model1.sh / run_model_d.sh.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
PY = sys.executable


def _run(args: list[str], log: Path | None = None) -> int:
    print(f"$ {' '.join(args)}" + (f"  > {log.name}" if log else ""), flush=True)
    if log is None:
        return subprocess.call([PY, *args], cwd=HERE)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as fh:
        return subprocess.call([PY, *args], cwd=HERE, stdout=fh, stderr=subprocess.STDOUT)


def _ok(name: str, code: int, log: Path | None = None) -> None:
    if code == 0:
        print(f"{name} done", flush=True)
    else:
        hint = f" (see {log})" if log else ""
        print(f"{name} FAILED{hint}", flush=True)


def _wait_pgrep(pattern: str, every_sec: int = 60) -> None:
    while True:
        code = subprocess.call(
            ["pgrep", "-f", pattern],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if code != 0:
            return
        print(f"{time.strftime('%H:%M')} waiting...", flush=True)
        time.sleep(every_sec)


def recipe_fair() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["merged_features", "baseline_only", "model_a", "model_b", "model_c"]:
        log = LOGS / f"{name}.log"
        _ok(name, _run(["run_fair.py", name, "--n", "5"], log), log)
    log = LOGS / "pick_best.log"
    _ok("pick best", _run(["pick_best_vs_sop.py"], log), log)
    print("ALL DONE", flush=True)


def recipe_model1() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    _wait_pgrep("run_all_fair.sh", every_sec=60)
    for name in ["merged_features", "baseline_only", "model_a", "model_b", "model_c"]:
        log = LOGS / f"{name}_model1.log"
        _ok(f"{name} model1", _run(["run_fair.py", name, "--config", "model1", "--n", "5"], log), log)
    print("ALL MODEL1 DONE", flush=True)


def recipe_model_d() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / "model_d.log"
    _ok("model_d model2", _run(["run_fair.py", "model_d", "--config", "model2", "--n", "5"], log), log)
    log = LOGS / "model_d_model1.log"
    _ok("model_d model1", _run(["run_fair.py", "model_d", "--config", "model1", "--n", "5"], log), log)
    log = LOGS / "analyze_final.log"
    _ok("analysis", _run(["analyze_fair.py"], log), log)
    log = LOGS / "paired_tests.log"
    _ok("paired tests", _run(["paired_tests.py"], log), log)
    print("ALL DONE", flush=True)


RECIPES = {
    "fair": recipe_fair,
    "model1": recipe_model1,
    "model_d": recipe_model_d,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", nargs="?", default="list")
    args = p.parse_args()
    if args.recipe == "list":
        print("Recipes:", ", ".join(RECIPES))
        print("For report batches use: merge_feature/indel_experiment/run_batch.py")
        return
    if args.recipe not in RECIPES:
        sys.exit(f"Unknown recipe {args.recipe!r}")
    RECIPES[args.recipe]()


if __name__ == "__main__":
    main()
