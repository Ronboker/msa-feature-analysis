"""Named batch recipes for the common indel_experiment runs.

Same commands as the old shell wrappers: seeds, dataset tags, and result paths
are unchanged. Dated night / one-off scripts live in archive_night_runs/.

Usage:
    python run_batch.py list
    python run_batch.py fair
    python run_batch.py model1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
RESULTS = HERE / "results"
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


def _exists(*rel: str) -> bool:
    return all((HERE / r).exists() for r in rel)


def _wait_pgrep(pattern: str, every_sec: int = 300) -> None:
    """Wait while another training process matching pattern is running."""
    while True:
        code = subprocess.call(
            ["pgrep", "-f", pattern],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if code != 0:
            return
        print(f"{time.strftime('%H:%M')} another training is running - waiting {every_sec // 60} min", flush=True)
        time.sleep(every_sec)


def recipe_fair() -> None:
    """Fair Model 2: five datasets × 5 seeds, then pick-best vs SoP."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["merged_features", "baseline_only", "model_a", "model_b", "model_c"]:
        log = LOGS / f"{name}.log"
        _ok(name, _run(["run_fair.py", name, "--n", "5"], log), log)
    log = LOGS / "pick_best.log"
    _ok("pick best", _run(["pick_best_vs_sop.py"], log), log)
    print("ALL DONE", flush=True)


def recipe_model1() -> None:
    """Fair Model 1 on the same five datasets (waits for run_all_fair.sh)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    _wait_pgrep("run_all_fair.sh", every_sec=60)
    for name in ["merged_features", "baseline_only", "model_a", "model_b", "model_c"]:
        log = LOGS / f"{name}_model1.log"
        _ok(f"{name} model1", _run(["run_fair.py", name, "--config", "model1", "--n", "5"], log), log)
    print("ALL MODEL1 DONE", flush=True)


def recipe_model_d() -> None:
    """Model D on Model 2 and Model 1, then analyze_fair + paired_tests."""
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


def recipe_d_10seeds() -> None:
    """Extend model_d and model_d_hp with seeds 5–9, then compare."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["model_d", "model_d_hp"]:
        log = LOGS / f"{name}_seeds5-9.log"
        _ok(f"{name} seeds 5-9", _run(["run_fair.py", name, "--config", "model2", "--seeds", "5,6,7,8,9"], log), log)
    _run(["compare_d_10seeds.py"])


def recipe_a_10seeds() -> None:
    """Extend model_a and model_a_dayhoff with seeds 5–9 (skip if done)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["model_a", "model_a_dayhoff"]:
        if _exists(f"results/{name}_seeds5-9_fair.json"):
            print(f"{name} seeds 5-9 already done - skipped", flush=True)
            continue
        log = LOGS / f"{name}_seeds5-9.log"
        _ok(f"{name} seeds 5-9", _run(["run_fair.py", name, "--config", "model2", "--seeds", "5,6,7,8,9"], log), log)
    _run(["compare_10seeds.py", "model_a", "model_a_dayhoff"])


def recipe_replace_sop() -> None:
    """D−12 / E / Dayhoff replacement vs Model D (5 seeds)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["model_d_nosubst", "model_d_subst2pairs", "model_d_subst2dayhoff"]:
        if _exists(f"results/{name}_fair.json"):
            print(f"{name} already done - skipped", flush=True)
            continue
        log = LOGS / f"{name}.log"
        _ok(name, _run(["run_fair.py", name, "--config", "model2", "--n", "5"], log), log)
    for name in ["model_d_nosubst", "model_d_subst2pairs", "model_d_subst2dayhoff"]:
        print(flush=True)
        _run(["compare_10seeds.py", "model_d", name])


def recipe_replace_sop_10seeds() -> None:
    """Seeds 5–9 for the pure-substitution replacement sets."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["model_d_nosubst", "model_d_subst2pairs", "model_d_subst2dayhoff"]:
        if _exists(f"results/{name}_seeds5-9_fair.json"):
            print(f"{name} seeds 5-9 already done - skipped", flush=True)
            continue
        log = LOGS / f"{name}_seeds5-9.log"
        _ok(f"{name} seeds 5-9", _run(["run_fair.py", name, "--config", "model2", "--seeds", "5,6,7,8,9"], log), log)
    for name in ["model_d_nosubst", "model_d_subst2pairs", "model_d_subst2dayhoff"]:
        print(flush=True)
        _run(["compare_10seeds.py", "model_d", name])


def recipe_replace_all_10seeds() -> None:
    """Seeds 5–9 for all replacement experiments, then paired comparisons."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["model_d_nosubst", "model_d_subst2pairs", "model_d_subst2dayhoff", "model_d_nounw", "model_d_unw2pairs"]:
        if _exists(f"results/{name}_seeds5-9_fair.json"):
            print(f"{name} seeds 5-9 already done - skipped", flush=True)
            continue
        log = LOGS / f"{name}_seeds5-9.log"
        _ok(f"{name} seeds 5-9", _run(["run_fair.py", name, "--config", "model2", "--seeds", "5,6,7,8,9"], log), log)
    print("\n===== 10-seed comparisons =====", flush=True)
    for name in ["model_d_nosubst", "model_d_subst2pairs", "model_d_subst2dayhoff"]:
        print(flush=True)
        _run(["compare_10seeds.py", "model_d", name])
    print(flush=True)
    _run(["compare_10seeds.py", "model_d_subst2pairs", "model_d_unw2pairs"])
    print(flush=True)
    _run(["compare_10seeds.py", "model_d_nosubst", "model_d_nounw"])


def recipe_history() -> None:
    """Overfitting history for replacement models (3 seeds)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    _wait_pgrep("run_fair.py|run_replace_all_10seeds")
    for name in ["model_d", "model_a", "model_d_subst2pairs", "model_d_unw2pairs", "model_a_dayhoff"]:
        print(f"=== {time.strftime('%H:%M')} {name} ===", flush=True)
        log = LOGS / f"{name}_hist.log"
        code = _run(["run_history.py", name, "--seeds", "12345,1,2"], log)
        if code != 0:
            print(f"!! {name} failed - see {log}", flush=True)
    print(f"=== {time.strftime('%H:%M')} all done ===", flush=True)
    _run(["analyze_history.py"])


def recipe_history_all() -> None:
    """Overfitting history for all OrthoMaM sets × Model 1/2."""
    LOGS.mkdir(parents=True, exist_ok=True)
    _wait_pgrep("run_optuna|run_tuned|run_fair.py|run_replace_all_10seeds|run_history.py")
    print(f"=== {time.strftime('%H:%M')} quick test of the Model 1 path ===", flush=True)
    log = LOGS / "history_model1_quick_test.log"
    if _run(["run_history.py", "model_d", "--config", "model1", "--quick"], log) != 0:
        print(f"!! quick test failed - see {log}", flush=True)
        sys.exit(1)
    for config in ["model2", "model1"]:
        for name in ["baseline_only", "merged_features", "model_a", "model_b", "model_c", "model_d"]:
            print(f"=== {time.strftime('%H:%M')} {name} [{config}] ===", flush=True)
            log = LOGS / f"{name}_{config}_hist.log"
            if _run(["run_history.py", name, "--config", config, "--seeds", "12345,1,2"], log) != 0:
                print(f"!! {name} {config} failed", flush=True)
    for name in ["model_d", "model_a", "model_d_subst2pairs"]:
        best = RESULTS / "optuna" / f"{name}_best.json"
        if best.is_file():
            print(f"=== {time.strftime('%H:%M')} {name} [model2, Optuna settings] ===", flush=True)
            log = LOGS / f"{name}_tuned_hist.log"
            if _run(["run_history.py", name, "--tuned", "--seeds", "12345,1,2"], log) != 0:
                print(f"!! {name} tuned failed", flush=True)
    print(f"=== {time.strftime('%H:%M')} all done ===", flush=True)
    _run(["analyze_history.py"])


def recipe_rf() -> None:
    """Random forest on six sets (waits for other trainings)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    _wait_pgrep("run_optuna.py|run_tuned.py|run_history.py|run_fair.py|run_replace_all_10seeds")
    print(f"=== {time.strftime('%H:%M')} quick test (20 trees) ===", flush=True)
    log = LOGS / "rf_quick_test.log"
    if _run(["run_rf.py", "model_d", "--quick"], log) != 0:
        print(f"!! quick test failed - see {log}", flush=True)
        sys.exit(1)
    for name in ["model_d", "model_a", "baseline_only", "merged_features", "model_b", "model_c"]:
        print(f"=== {time.strftime('%H:%M')} RF {name} ===", flush=True)
        log = LOGS / f"{name}_rf.log"
        if _run(["run_rf.py", name, "--seeds", "12345,1,2"], log) != 0:
            print(f"!! RF {name} failed", flush=True)
    print(f"=== {time.strftime('%H:%M')} summary ===", flush=True)
    _run(["summarize_rf.py"])
    _run(["paper_metrics.py", "--compare", "model_d_rf", "model_a_rf"])
    _run(["paper_metrics.py", "--compare", "model_d_rf", "model_c_rf"])
    print(f"=== {time.strftime('%H:%M')} all done ===", flush=True)


def recipe_learning_curve() -> None:
    """Learning curve for Model D and A at 25/50/75% of training families."""
    LOGS.mkdir(parents=True, exist_ok=True)
    _wait_pgrep("run_optuna.py|run_tuned.py|run_history.py|run_fair.py|run_rf.py")
    print(f"=== {time.strftime('%H:%M')} quick test ===", flush=True)
    log = LOGS / "learning_curve_quick_test.log"
    if _run(["run_history.py", "model_d", "--frac", "0.5", "--quick"], log) != 0:
        print(f"!! quick test failed - see {log}", flush=True)
        sys.exit(1)
    for frac in ["0.25", "0.5", "0.75"]:
        for name in ["model_d", "model_a"]:
            print(f"=== {time.strftime('%H:%M')} {name} on {frac} of the training families ===", flush=True)
            log = LOGS / f"{name}_learning_curve.log"
            if _run(["run_history.py", name, "--frac", frac, "--seeds", "12345,1,2"], log) != 0:
                print("!! failed", flush=True)
    print(f"=== {time.strftime('%H:%M')} learning curve ===", flush=True)
    _run(["learning_curve.py"])
    print(f"=== {time.strftime('%H:%M')} all done ===", flush=True)


def recipe_fs_checkpoints() -> None:
    """Forward-selection top-k feature checkpoints (10/20/40/60)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for k in [10, 20, 40, 60]:
        log = LOGS / f"model_fs_top{k}.log"
        _ok(f"top{k}", _run(["run_fair.py", f"model_fs_top{k}", "--config", "model2", "--n", "5"], log), log)
    for name in ["model_d", "merged_features", "model_fs_top10", "model_fs_top20", "model_fs_top40", "model_fs_top60"]:
        path = RESULTS / f"{name}_fair.json"
        if not path.is_file():
            print(f"{name} missing", flush=True)
            continue
        s = json.loads(path.read_text())["summary"]
        print(
            f"{name:18s} pearson {s['pearson_r']['mean']:.4f}±{s['pearson_r']['std']:.4f}  "
            f"top50 {s['top50_percentage']['mean']:.1f}±{s['top50_percentage']['std']:.1f}",
            flush=True,
        )


def recipe_aa_groups_a() -> None:
    """Model A with AA-group counts instead of 231 pairs."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["model_a_hp", "model_a_dayhoff"]:
        log = LOGS / f"{name}.log"
        _ok(name, _run(["run_fair.py", name, "--config", "model2", "--n", "5"], log), log)
    _run(["compare_clustered_A.py"])


def recipe_aa_groups_d() -> None:
    """Model D plus AA-group features vs Model D."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["model_d_hp", "model_d_dayhoff"]:
        log = LOGS / f"{name}.log"
        _ok(name, _run(["run_fair.py", name, "--config", "model2", "--n", "5"], log), log)
    _run(["compare_clustered_A.py"])


def recipe_clustered_a() -> None:
    """Cluster-reduced Model A (rep / mean) vs full Model A."""
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in ["model_a_rep", "model_a_mean"]:
        log = LOGS / f"{name}.log"
        _ok(name, _run(["run_fair.py", name, "--config", "model2", "--n", "5"], log), log)
    _run(["compare_clustered_A.py"])


def recipe_within_aligner() -> None:
    """Step A: within-aligner Model 2 for D and E (5 seeds)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    _wait_pgrep("run_optuna.py|run_tuned.py|run_history.py|run_fair.py|run_rf.py")
    print(f"=== {time.strftime('%H:%M')} quick test ===", flush=True)
    log = LOGS / "model_d_wa_quick_test.log"
    if _run(["run_history.py", "model_d", "--within-aligner", "--quick"], log) != 0:
        print("!! quick test failed", flush=True)
        sys.exit(1)
    for name in ["model_d", "model_d_subst2pairs"]:
        print(f"=== {time.strftime('%H:%M')} {name} within-aligner, 5 seeds ===", flush=True)
        log = LOGS / f"{name}_wa_hist.log"
        if _run(["run_history.py", name, "--within-aligner", "--seeds", "12345,1,2,3,4"], log) != 0:
            print(f"!! {name} failed", flush=True)
    print(f"=== {time.strftime('%H:%M')} comparisons ===", flush=True)
    _run(["within_aligner_compare.py", "model_d_hist", "model_d_wa_hist"])
    _run(["within_aligner_compare.py", "model_d_subst2pairs_hist", "model_d_subst2pairs_wa_hist"])
    _run(["within_aligner_compare.py", "model_d_wa_hist", "model_d_subst2pairs_wa_hist"])
    print(f"=== {time.strftime('%H:%M')} all done ===", flush=True)


RECIPES = {
    "fair": recipe_fair,
    "model1": recipe_model1,
    "model_d": recipe_model_d,
    "d_10seeds": recipe_d_10seeds,
    "a_10seeds": recipe_a_10seeds,
    "replace_sop": recipe_replace_sop,
    "replace_sop_10seeds": recipe_replace_sop_10seeds,
    "replace_all_10seeds": recipe_replace_all_10seeds,
    "history": recipe_history,
    "history_all": recipe_history_all,
    "rf": recipe_rf,
    "learning_curve": recipe_learning_curve,
    "fs_checkpoints": recipe_fs_checkpoints,
    "aa_groups_a": recipe_aa_groups_a,
    "aa_groups_d": recipe_aa_groups_d,
    "clustered_a": recipe_clustered_a,
    "within_aligner": recipe_within_aligner,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", nargs="?", default="list", help="recipe name, or 'list'")
    args = p.parse_args()
    if args.recipe == "list":
        print("Recipes:")
        for name in RECIPES:
            doc = (RECIPES[name].__doc__ or "").strip().splitlines()[0] if RECIPES[name].__doc__ else ""
            print(f"  {name:22s} {doc}")
        print("\nDated night / one-off shells: archive_night_runs/ (see NIGHT_RUNS.md)")
        return
    if args.recipe not in RECIPES:
        print(f"Unknown recipe {args.recipe!r}. Use: python run_batch.py list", file=sys.stderr)
        sys.exit(2)
    RECIPES[args.recipe]()


if __name__ == "__main__":
    main()
