"""Backward feature elimination with retraining for Model 2 (the single run behind report Section 3.2 / Fig. 3).

Each round retrains Model 2 on the remaining features, computes the permutation importance of every feature on the
test MSA-batches and removes the least important one; the within-MSA-batch Spearman correlation is recorded per round.
One train/test split (seed 1234); features and the best round are chosen on the test set, so the result may be
optimistic. The repeated, validated version (5 seeds, per aligner, added features) is cluster_sbfe/sbfe_multi.py.
Writes results/02_feature_selection/sbfe_full/seed_1234/<dataset>/ (history, removed features, curve).
Usage: python sequential_elimination_full.py --help
"""
from __future__ import annotations
import sys
import gc
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split as skl_train_test_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.config.config import FeatureConfig, TrainConfig, OutputConfig, DataConfig
from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.data_processing.scaling import FeatureScaler
from dl_model.modeling.model_train import Trainer

import warnings
warnings.filterwarnings("ignore", message=".*PyDataset.*super.*__init__.*")

logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("dl_model").setLevel(logging.ERROR)

# ── PATHS 
LAB_ROOT = Path(__file__).resolve().parents[2]

DATA_FILES = {
    "balibase": LAB_ROOT / "balibase_features_w_aligner_090426.csv",
    "orthomam": LAB_ROOT / "orthomam_features_w_aligner_090426.csv",
}

TARGET_COL  = "dseq_from_true"
GROUP_COL   = "code1"
ALIGNER_COL = "aligner"

FLOOR      = 0.85
SPLIT_SEED = 1234

TRAIN_CFGS = {
    ("balibase", "model1"): TrainConfig(
        epochs=50, batch_size=64, learning_rate=0.00009,
        neurons=(64, 64, 512, 128), dropout_rate=0.1,
        regularizer_name="l1_l2", l1=2.77e-6, l2=1.03e-5,
        loss_fn="mse", batch_generation="standard",
    ),
    ("balibase", "model2"): TrainConfig(
        epochs=50, batch_size=64, learning_rate=0.0022,
        neurons=(190, 180, 256, 0), dropout_rate=0.32,
        regularizer_name="l1_l2", l1=2.83e-5, l2=4.16e-7,
        loss_fn="custom_mse", top_k=8, mse_weight=1.0, ranking_weight=0.28,
        batch_generation="custom",
    ),
    ("orthomam", "model1"): TrainConfig(
        epochs=50, batch_size=128, learning_rate=0.0001,
        neurons=(256, 16, 128, 64), dropout_rate=0.34,
        regularizer_name="l2", l2=6.77e-5,
        loss_fn="mse", batch_generation="standard",
    ),
    ("orthomam", "model2"): TrainConfig(
        epochs=50, batch_size=32, learning_rate=0.0022,
        neurons=(64, 128, 64, 512), dropout_rate=0.24,
        regularizer_name="l2", l2=1.65e-5,
        loss_fn="custom_mse", top_k=8, mse_weight=1.0, ranking_weight=1.33,
        batch_generation="custom",
    ),
}

FEAT_CFGS = {
    "model1": FeatureConfig(mode=1, remove_correlated_features=False,
                            scaler_type_features="standard", scaler_type_labels="standard"),
    "model2": FeatureConfig(mode=1, remove_correlated_features=False,
                            scaler_type_features="rank",     scaler_type_labels="rank"),
}

METRIC_KIND = {"model1": "pearsonr", "model2": "spearmanr"}

SILENT_OUT = OutputConfig(
    out_dir="/tmp/sbfe_tmp",
    verbose=False,
    save_model=False, save_scaled_csv=False, save_predictions_csv=False,
    save_plots=False, save_features_csv=False, save_scaler=False,
)


# ── DATA 
def load_split_data(dataset: str, seed: int = SPLIT_SEED, test_size: float = 0.20):
    data_file = DATA_FILES[dataset]
    print(f"  Reading {data_file.name} …")
    df_raw = read_features(str(data_file))
    cfg    = DataConfig(features_file=str(data_file),
                        true_score_name=TARGET_COL,
                        test_size=0.0, predict_mode=True)
    df = DatasetPreprocessor(cfg).preprocess(df_raw)
    df[GROUP_COL] = df[GROUP_COL].astype(str)

    unique_fam = np.unique(df[GROUP_COL].values)
    train_fam, test_fam_arr = skl_train_test_split(
        unique_fam, test_size=test_size, random_state=seed
    )
    test_fam   = set(test_fam_arr)
    test_mask  = df[GROUP_COL].isin(test_fam).values
    train_mask = ~test_mask

    df_train = df[train_mask].reset_index(drop=True)
    df_test  = df[test_mask].reset_index(drop=True)

    drop = {TARGET_COL, GROUP_COL, ALIGNER_COL, "code", "ssp_from_true", "dpos_from_true"}
    feat_names = [c for c in df.columns
                  if c not in drop and pd.api.types.is_numeric_dtype(df[c])]

    print(f"  Train : {len(df_train):,} rows  ({df_train[GROUP_COL].nunique()} families)")
    print(f"  Test  : {len(df_test):,} rows  ({df_test[GROUP_COL].nunique()} families)")
    print(f"  Features : {len(feat_names)}")
    return df_train, df_test, feat_names


# METRIC
def per_family_metric(y_true, y_hat, families, kind):
    vals = []
    for fam in np.unique(families):
        mask = families == fam
        if mask.sum() < 3:
            continue
        yt, yh = y_true[mask], y_hat[mask]
        r = pearsonr(yt, yh)[0] if kind == "pearsonr" else spearmanr(yt, yh)[0]
        if not np.isnan(r):
            vals.append(r)
    return float(np.mean(vals)) if vals else float("nan")


# SCALE + TRAIN
def scale_and_train(df_train, df_test, active_names, feat_cfg, train_cfg):
    X_train_df = df_train[active_names].fillna(0)
    X_test_df  = df_test[active_names].fillna(0)
    y_train    = df_train[TARGET_COL]
    y_test     = df_test[TARGET_COL]
    groups_train = df_train[GROUP_COL]
    groups_test  = df_test[GROUP_COL]

    fs = FeatureScaler(feat_cfg)
    X_train_s, X_test_s = fs.fit_transform_X(df_train, df_test, X_train_df, X_test_df)
    y_train_s, y_test_s = fs.transform_y(y_train, y_test, groups_train, groups_test)

    trainer = Trainer(SILENT_OUT)
    results = trainer.fit_predict(
        X_train=X_train_s, y_train=y_train_s,
        X_test=X_test_s,   y_test=y_test_s,
        train_cfg=train_cfg,
        train_df=df_train,
        groups_train=groups_train,
        aligners_train=df_train[ALIGNER_COL],
    )
    return results["model"], X_test_s, y_test.values, groups_test.values


# PERMUTATION IMPORTANCE
def permutation_importance(model, X_test_s, y_test, families, active_names, metric_kind, rng):
    baseline = per_family_metric(
        y_test, model.predict(X_test_s, verbose=0).flatten(), families, metric_kind
    )
    importances = {}
    for i, fname in enumerate(active_names):
        X_perm = X_test_s.copy()
        rng.shuffle(X_perm[:, i])
        score = per_family_metric(
            y_test, model.predict(X_perm, verbose=0).flatten(), families, metric_kind
        )
        importances[fname] = baseline - score
    return importances


# FULL SBFE LOOP
def run_sbfe_full(dataset: str, model_key: str):
    feat_cfg    = FEAT_CFGS[model_key]
    train_cfg   = TRAIN_CFGS[(dataset, model_key)]
    metric_kind = METRIC_KIND[model_key]
    label       = f"{dataset.upper()}_{model_key.upper()}"

    out_dir = (Path(__file__).parent / "ablation_output" / "sbfe_full" / f"seed_{SPLIT_SEED}" / label)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "sbfe_full_history.csv"

    metric_name = "Pearson r" if metric_kind == "pearsonr" else "Spearman ρ"
    print(f"\n{'='*62}")
    print(f"SBFE Full Run (no tolerance stop)  [{label}]")
    print(f"  Metric    : per-family {metric_name}")
    print(f"  Hard floor: {FLOOR}   (Tolerance: DISABLED)")
    print("=" * 62)

    print("\nLoading data …")
    df_train, df_test, feat_names = load_split_data(dataset)

    rng = np.random.default_rng(42)

    resume = history_path.exists()
    if resume:
        prev = pd.read_csv(history_path)
        history = prev.to_dict("records")
        removed_so_far = prev["feature_removed"].dropna().tolist()
        active_names = [f for f in feat_names if f not in removed_so_far]

        best_idx      = prev["metric"].idxmax()
        best_metric   = float(prev.loc[best_idx, "metric"])
        best_round    = int(prev.loc[best_idx, "round"])
        removed_before_best = prev[prev["round"] < best_round]["feature_removed"].dropna().tolist()
        best_features = [f for f in feat_names if f not in removed_before_best]

        baseline_metric = float(prev.loc[prev["round"] == 0, "metric"].values[0])
        below = prev[(prev["round"] > 0) & (prev["metric"] < baseline_metric)]
        first_drop_round = int(below["round"].min()) if not below.empty else None

        already_stopped = (prev["stop_reason"].fillna("") == "floor").any() or len(active_names) <= 1
        round_num = int(prev["round"].max()) + 1

        print(f"\n↻  Resuming from checkpoint: {len(history)} rounds already done "
              f"({len(active_names)} features remaining), continuing at round {round_num}")
        if already_stopped:
            print("   (checkpoint already reached its stopping point — nothing left to run)")
    else:
        active_names     = list(feat_names)
        history          = []
        best_metric      = -np.inf
        best_features    = list(feat_names)
        best_round       = 0
        first_drop_round = None   # first round where metric < round-0 baseline
        baseline_metric  = None   # metric at round 0
        round_num        = 0
        already_stopped  = False

    pbar = tqdm(desc=label, unit="round", total=len(feat_names) - 1, initial=round_num)

    while len(active_names) > 1 and not already_stopped:
        pbar.set_postfix({"n_feat": len(active_names), "best": f"{best_metric:.4f}"})
        print(f"\n[Round {round_num}]  {len(active_names)} features …", flush=True)

        model, X_test_s, y_test, families = scale_and_train(
            df_train, df_test, active_names, feat_cfg, train_cfg
        )

        y_hat   = model.predict(X_test_s, verbose=0).flatten()
        current = per_family_metric(y_test, y_hat, families, metric_kind)
        print(f"       metric = {current:.4f}  (best = {best_metric:.4f})", flush=True)

        if round_num == 0:
            baseline_metric = current

        is_best = current > best_metric
        if is_best:
            best_metric   = current
            best_features = list(active_names)
            best_round    = round_num

        if first_drop_round is None and round_num > 0 and current < baseline_metric:
            first_drop_round = round_num
            print(f"       ↓ First drop below baseline ({baseline_metric:.4f}) at round {round_num}", flush=True)

        # Only hard floor stops the run
        if current < FLOOR:
            print(f"\n⛔  Hard floor: {current:.4f} < {FLOOR}  → STOP")
            history.append({"round": round_num, "n_features": len(active_names),
                            "metric": current, "feature_removed": None,
                            "is_best": is_best, "stop_reason": "floor"})
            pbar.update(1)
            break

        print(f"       Computing permutation importance …", flush=True)
        importances  = permutation_importance(
            model, X_test_s, y_test, families, active_names, metric_kind, rng
        )
        drop_feature = min(importances, key=importances.get)
        print(f"       Drop : '{drop_feature}'  (imp={importances[drop_feature]:+.5f})", flush=True)

        history.append({"round": round_num, "n_features": len(active_names),
                        "metric": current, "feature_removed": drop_feature,
                        "is_best": is_best, "stop_reason": ""})

        # Checkpoint after every round
        pd.DataFrame(history).to_csv(out_dir / "sbfe_full_history.csv", index=False)

        active_names.remove(drop_feature)
        round_num += 1
        pbar.update(1)

        # Free the just-trained model's graph/session state before building the next one.
        # Each round constructs a brand-new Keras model; without this, memory accumulates
        # round over round until the OS kills the process (observed: silent death, no traceback).
        del model
        tf.keras.backend.clear_session()
        gc.collect()

    pbar.close()

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "sbfe_full_history.csv", index=False)
    (out_dir / "sbfe_best_features.txt").write_text("\n".join(best_features))

    print(f"\n{'='*62}")
    print(f"SUMMARY  [{label}]")
    print(f"  Total rounds    : {round_num}")
    print(f"  Baseline (R0)   : {baseline_metric:.4f}")
    print(f"  Best round      : {best_round}  →  {len(best_features)} features  (metric={best_metric:.4f})")
    if first_drop_round is not None:
        fdp_feat = hist_df[hist_df["round"] == first_drop_round]["n_features"].values[0]
        fdp_val  = hist_df[hist_df["round"] == first_drop_round]["metric"].values[0]
        print(f"  First drop      : round {first_drop_round}  →  {fdp_feat} features  (metric={fdp_val:.4f})")
    else:
        print(f"  First drop      : never dropped below baseline")
    print(f"  Optimal features ({len(best_features)}):")
    for f in best_features:
        print(f"    • {f}")
    print("=" * 62)

    _plot(hist_df, best_round, best_metric, baseline_metric, first_drop_round,
          label, metric_kind, out_dir)


def _plot(hist_df, best_round, best_metric, baseline_metric, first_drop_round,
          label, metric_kind, out_dir):
    valid = hist_df.dropna(subset=["metric"])
    metric_name = "Pearson r" if metric_kind == "pearsonr" else "Spearman ρ"

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(valid["n_features"], valid["metric"],
            color="#2980b9", linewidth=2.0, zorder=3,
            label=f"Per-family {metric_name}")
    ax.axhline(FLOOR, color="#e74c3c", linewidth=1.2, linestyle="--",
               label=f"Hard floor = {FLOOR}")
    if baseline_metric is not None:
        ax.axhline(baseline_metric, color="#7f8c8d", linewidth=1.0, linestyle=":",
                   label=f"Baseline (all features) = {baseline_metric:.4f}")

    # Mark global best
    br = hist_df[hist_df["round"] == best_round]
    if not br.empty:
        bx = int(br["n_features"].values[0])
        by = float(br["metric"].values[0])
        ax.scatter([bx], [by], color="#27ae60", s=160, zorder=5,
                   label=f"Global best: {by:.4f}  ({bx} features)")
        ax.annotate(f"Best\n{by:.4f}\n{bx} feat",
                    (bx, by), xytext=(bx + 3, by + 0.005),
                    fontsize=9, color="#1e8449", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#1e8449"))

    # Mark first drop below baseline
    if first_drop_round is not None:
        fd = hist_df[hist_df["round"] == first_drop_round]
        if not fd.empty:
            fx = int(fd["n_features"].values[0])
            fy = float(fd["metric"].values[0])
            ax.scatter([fx], [fy], color="#e67e22", s=130, zorder=5, marker="v",
                       label=f"First drop: {fy:.4f}  ({fx} features)")
            ax.annotate(f"First drop\n{fy:.4f}\n{fx} feat",
                        (fx, fy), xytext=(fx + 3, fy - 0.018),
                        fontsize=9, color="#d35400", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#d35400"))

    ax.invert_xaxis()
    ax.set_xlabel("Number of remaining features  →  fewer", fontsize=11)
    ax.set_ylabel(f"Per-family {metric_name}  (test set)", fontsize=11)
    ax.set_title(
        f"SBFE Full Run  [{label}]\n"
        f"No tolerance stop  |  Floor={FLOOR}  |  seed={SPLIT_SEED}",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(alpha=0.25)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    plt.tight_layout()
    out = out_dir / "sbfe_full_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {out}")


# MAIN
def main():
    parser = argparse.ArgumentParser(description="SBFE full run (no tolerance stop)")
    parser.add_argument("--dataset", choices=["balibase", "orthomam"], required=True)
    parser.add_argument("--model",   choices=["model1", "model2"],      required=True)
    args = parser.parse_args()
    run_sbfe_full(args.dataset, args.model)


if __name__ == "__main__":
    main()
