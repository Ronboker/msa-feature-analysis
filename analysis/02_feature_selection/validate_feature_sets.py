"""
Multi-Seed Validation of Candidate Feature Sets
================================================
Takes the SBFE history produced by sequential_elimination_full.py and
re-trains a handful of candidate feature sets (NOT the whole SBFE loop)
across several train/test split seeds, to check whether a candidate's
metric is a real signal or just noise from one particular split.

Usage:
  python validate_feature_sets.py --dataset balibase --model model2
  python validate_feature_sets.py --dataset balibase --model model2 --top-n 8 --seeds 1234 42 7 99 2024
  python validate_feature_sets.py --dataset balibase --model model2 --rounds 0 1 5 20   # explicit rounds
"""
from __future__ import annotations

import sys
import gc
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Reuse the exact same data loading / training / metric code used for the
# actual SBFE run, so validation numbers are directly comparable.
from sequential_elimination_full import (
    load_split_data, scale_and_train, per_family_metric,
    FEAT_CFGS, TRAIN_CFGS, METRIC_KIND,
)

DEFAULT_SEEDS = [1234, 42, 7, 99, 2024]


def reconstruct_feature_set(feat_names: list[str], hist_df: pd.DataFrame, round_num: int) -> list[str]:
    """Feature set active AT round_num = full list minus everything removed in earlier rounds."""
    removed = hist_df[hist_df["round"] < round_num]["feature_removed"].dropna().tolist()
    return [f for f in feat_names if f not in removed]


def pick_candidate_rounds(hist_df: pd.DataFrame, top_n: int) -> list[int]:
    valid = hist_df.dropna(subset=["metric"])
    best_round = int(valid.loc[valid["metric"].idxmax(), "round"])
    top_rounds = valid.sort_values("metric", ascending=False)["round"].head(top_n).astype(int).tolist()
    if best_round not in top_rounds:
        top_rounds.append(best_round)
    return sorted(set(top_rounds))


def main():
    parser = argparse.ArgumentParser(description="Multi-seed validation of SBFE candidate feature sets")
    parser.add_argument("--dataset", choices=["balibase", "orthomam"], required=True)
    parser.add_argument("--model",   choices=["model1", "model2"],      required=True)
    parser.add_argument("--top-n", type=int, default=5,
                        help="Number of top-metric rounds to validate (default 5)")
    parser.add_argument("--rounds", type=int, nargs="*", default=None,
                        help="Explicit round numbers to validate instead of --top-n")
    parser.add_argument("--seeds", type=int, nargs="*", default=DEFAULT_SEEDS,
                        help=f"Seeds for validation (default: {DEFAULT_SEEDS})")
    parser.add_argument("--run-seed", type=int, default=1234,
                        help="Seed the original SBFE run used (to locate its history file)")
    args = parser.parse_args()

    label = f"{args.dataset.upper()}_{args.model.upper()}"
    run_dir = (Path(__file__).parent / "ablation_output" / "sbfe_full"
               / f"seed_{args.run_seed}" / label)
    hist_path = run_dir / "sbfe_full_history.csv"
    if not hist_path.exists():
        raise FileNotFoundError(f"No history found at {hist_path} — has the SBFE full run produced output yet?")

    hist_df = pd.read_csv(hist_path)
    print(f"Loaded {len(hist_df)} rounds from {hist_path}")

    # Feature names come from the same data loader (order-preserving), independent of model.
    _, _, feat_names = load_split_data(args.dataset, seed=args.run_seed)

    candidate_rounds = args.rounds if args.rounds else pick_candidate_rounds(hist_df, args.top_n)
    print(f"Validating rounds: {candidate_rounds}")

    feat_cfg    = FEAT_CFGS[args.model]
    train_cfg   = TRAIN_CFGS[(args.dataset, args.model)]
    metric_kind = METRIC_KIND[args.model]

    results = []
    for round_num in candidate_rounds:
        features = reconstruct_feature_set(feat_names, hist_df, round_num)
        n_feat = len(features)
        orig_metric = hist_df.loc[hist_df["round"] == round_num, "metric"].values[0]
        print(f"\n{'='*62}\nRound {round_num}  ({n_feat} features)  original metric={orig_metric:.4f}\n{'='*62}")

        seed_scores = []
        for seed in args.seeds:
            df_train, df_test, _ = load_split_data(args.dataset, seed=seed)
            model, X_test_s, y_test, families = scale_and_train(
                df_train, df_test, features, feat_cfg, train_cfg
            )
            y_hat  = model.predict(X_test_s, verbose=0).flatten()
            metric = per_family_metric(y_test, y_hat, families, metric_kind)
            print(f"  seed={seed:<6} metric={metric:.4f}")
            seed_scores.append(metric)

            del model
            tf.keras.backend.clear_session()
            gc.collect()

        mean_m = float(np.mean(seed_scores))
        std_m  = float(np.std(seed_scores))
        print(f"  → mean={mean_m:.4f}  std={std_m:.4f}")

        results.append({
            "round": round_num, "n_features": n_feat,
            "original_metric": orig_metric,
            "mean_metric": mean_m, "std_metric": std_m,
            **{f"seed_{s}": v for s, v in zip(args.seeds, seed_scores)},
        })

    res_df = pd.DataFrame(results).sort_values("n_features", ascending=False)
    out_path = run_dir / "validation_results.csv"
    res_df.to_csv(out_path, index=False)

    print(f"\n{'='*62}\nVALIDATION SUMMARY  [{label}]\n{'='*62}")
    print(res_df[["round", "n_features", "original_metric", "mean_metric", "std_metric"]]
          .to_string(index=False))

    best = res_df.loc[res_df["mean_metric"].idxmax()]
    print(f"\nBest by mean across seeds: round {int(best['round'])}  "
          f"({int(best['n_features'])} features)  mean={best['mean_metric']:.4f}  std={best['std_metric']:.4f}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
