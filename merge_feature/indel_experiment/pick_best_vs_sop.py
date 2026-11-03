"""
The real goal: for every test family, pick the best MSA. This compares, per
family, the MSA the model picks (min predicted_score) against the MSA the
classic SoP picks (max sp_BLOSUM62_GO_-10_GE_-0.5), using the true
dseq_from_true (lower = better).

The SoP column is read from merged_features.csv (read-only), so it is used
here only as the baseline - model_a/model_b never saw it as a feature.

Reads every seed of every dataset trained by run_fair.py
(models/<name>_seed<seed>/prediction_*.csv), checks that all datasets were
tested on exactly the same families in each seed, and averages over seeds.

Reported per run:
  win / tie / loss vs SoP  - families where the model's pick is better / equal / worse
  mean_true_score_*        - average true score of the picked MSA (lower = better)
  mean_regret_*            - average gap between the picked MSA and the best MSA in the family
  top50_*                  - % of families where the pick is among the 50 truly best MSAs
  mean_rank_*              - average true rank of the picked MSA (1 = best)

Usage:
    python pick_best_vs_sop.py
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

# merged_features.csv has lived in merge_feature/, lab/ and lab/the data/ - use whichever exists
FEATURES_CANDIDATES = ["../merged_features.csv", "../../../merged_features.csv", "../../../the data/merged_features.csv"]
TRUE_SCORE = "dseq_from_true"
SOP_SCORE = "sp_BLOSUM62_GO_-10_GE_-0.5"
PRED_SCORE = "predicted_score"
TOP_N = 50

NAMES = ["merged_features", "baseline_only", "model_a", "model_b", "model_c"]
SEEDS = [12345, 1, 2, 3, 4]


def prediction_file(name: str, seed: int) -> Path:
    return Path(f"models/{name}_seed{seed}/prediction_DL_{name}_seed{seed}_mode1_dseq_from_true.csv")


def evaluate(features: pd.DataFrame, prediction_file: str) -> tuple[dict, pd.DataFrame]:
    preds = pd.read_csv(prediction_file, dtype={"code": str, "code1": str})
    df = features.merge(preds, on=["code", "code1"], how="inner")

    rows = []
    for fam, g in df.groupby("code1"):
        true = g[TRUE_SCORE].to_numpy()
        model_true = true[g[PRED_SCORE].to_numpy().argmin()]
        sop_true = true[g[SOP_SCORE].to_numpy().argmax()]
        best_true = true.min()
        rows.append({
            "code1": fam,
            "n_msas": len(g),
            "model_true_score": model_true,
            "sop_true_score": sop_true,
            "best_true_score": best_true,
            # rank 1 = best; ties get the best rank they share
            "model_rank": int((true < model_true).sum()) + 1,
            "sop_rank": int((true < sop_true).sum()) + 1,
            "vs_sop": "win" if model_true < sop_true else ("tie" if model_true == sop_true else "loss"),
        })
    fam_df = pd.DataFrame(rows)

    n = len(fam_df)
    counts = fam_df["vs_sop"].value_counts()
    summary = {
        "prediction_file": prediction_file,
        "n_families": n,
        "win_vs_sop_pct": 100 * counts.get("win", 0) / n,
        "tie_vs_sop_pct": 100 * counts.get("tie", 0) / n,
        "loss_vs_sop_pct": 100 * counts.get("loss", 0) / n,
        "mean_true_score_model": fam_df["model_true_score"].mean(),
        "mean_true_score_sop": fam_df["sop_true_score"].mean(),
        "mean_true_score_best": fam_df["best_true_score"].mean(),
        "mean_regret_model": (fam_df["model_true_score"] - fam_df["best_true_score"]).mean(),
        "mean_regret_sop": (fam_df["sop_true_score"] - fam_df["best_true_score"]).mean(),
        f"top{TOP_N}_model_pct": 100 * (fam_df["model_rank"] <= TOP_N).mean(),
        f"top{TOP_N}_sop_pct": 100 * (fam_df["sop_rank"] <= TOP_N).mean(),
        "mean_rank_model": fam_df["model_rank"].mean(),
        "mean_rank_sop": fam_df["sop_rank"].mean(),
    }
    return summary, fam_df


def main():
    runs = {(n, s): prediction_file(n, s) for n in NAMES for s in SEEDS if prediction_file(n, s).is_file()}
    missing = [f"{n}/seed{s}" for n in NAMES for s in SEEDS if (n, s) not in runs]
    if missing:
        print(f"missing (skipped): {missing}")
    if not runs:
        sys.exit("no prediction files found - run run_fair.py first")

    features_file = next((p for p in FEATURES_CANDIDATES if Path(p).is_file()), None)
    if features_file is None:
        sys.exit(f"merged_features.csv not found in any of {FEATURES_CANDIDATES}")
    print(f"SoP baseline + true scores from {features_file}")
    features = pd.read_csv(features_file, usecols=["code", "code1", TRUE_SCORE, SOP_SCORE],
                           dtype={"code": str, "code1": str})
    features = features[features[TRUE_SCORE] != "ERROR"]
    features[TRUE_SCORE] = features[TRUE_SCORE].astype(float)

    Path("pick_best").mkdir(exist_ok=True)
    per_seed = {}
    test_families = {}
    for (name, seed), path in runs.items():
        summary, fam_df = evaluate(features, str(path))
        per_seed[(name, seed)] = summary
        test_families[(name, seed)] = set(fam_df["code1"])
        fam_df.to_csv(f"pick_best/per_family_{name}_seed{seed}.csv", index=False)

    # fairness check: in each seed, every dataset must have the same test families
    for seed in SEEDS:
        sets = {n: test_families[(n, seed)] for n in NAMES if (n, seed) in test_families}
        if len({frozenset(v) for v in sets.values()}) > 1:
            sys.exit(f"UNFAIR: seed {seed} test families differ between datasets: "
                     f"{ {n: len(v) for n, v in sets.items()} }")
    print("fairness check passed: same test families for every dataset in each seed")

    keys = [k for k in next(iter(per_seed.values())) if k != "prediction_file"]
    mean_table, std_table = {}, {}
    for name in NAMES:
        rows = [per_seed[(name, s)] for s in SEEDS if (name, s) in per_seed]
        if rows:
            mean_table[f"{name} (n={len(rows)})"] = {k: np.mean([r[k] for r in rows]) for k in keys}
            std_table[name] = {k: np.std([r[k] for r in rows]) for k in keys}

    print("\n=== mean over seeds ===")
    print(pd.DataFrame(mean_table).round(4).to_string())
    print("\n=== std over seeds ===")
    print(pd.DataFrame(std_table).round(4).to_string())

    out = {
        "mean": mean_table,
        "std": std_table,
        "per_seed": {f"{n}_seed{s}": v for (n, s), v in per_seed.items()},
    }
    with open("pick_best/pick_best_summary.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("\nSaved to pick_best/pick_best_summary.json and pick_best/per_family_*.csv")


if __name__ == "__main__":
    main()
