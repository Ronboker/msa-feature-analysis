"""
Ablation study: train the model from scratch 153+1 times.
- Baseline: all 153 features
- Per feature: remove it, train fresh model, record performance drop

Usage:
    conda run -n dl_model_env python results_analyzer/ablation_study.py

Outputs (in results_analyzer/ablation_output/):
    ablation_results.csv         - metrics for baseline + each feature removed
    ablation_importance_bar.png  - bar chart sorted by importance
    ablation_top10.png           - zoomed-in top/bottom 10
"""
from __future__ import annotations
import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── project root on path ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig
from dl_model.config.constants import GROUP_COL, CODE_COL, ALIGNER_COL
from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.data_processing.features_selector import FeatureSelector
from dl_model.data_processing.scaling import FeatureScaler
import tensorflow as tf
from dl_model.modeling.model_train import Trainer
from dl_model.evaluation.metrics import per_msa_correlations, top50_percentage

logging.basicConfig(level=logging.WARNING)

# ── paths ─────────────────────────────────────────────────────────────────────
DATA_FILE = str(PROJECT_ROOT / "SoP_Results/SoP_Results/balibase_features_w_aligner_090426.csv")
OUT_DIR = Path(__file__).parent / "ablation_output"
OUT_DIR.mkdir(exist_ok=True)

TRUE_SCORE = "dseq_from_true"
RANDOM_STATE = 12345

# ── model config — identical to the original trained model ────────────────────
TRAIN_CFG = TrainConfig(
    epochs=50,
    batch_size=32,
    learning_rate=0.0022,
    neurons=(64, 128, 64, 512),
    dropout_rate=0.24,
    regularizer_name="l2",
    l2=1.65e-5,
    loss_fn="custom_mse",
    alpha=0,
    eps=0,
    top_k=8,
    ranking_weight=1.33,
    margin=0.0,
    batch_generation="custom",
    repeats=1,
    mixed_portion=0.0,
    per_aligner=False,
)

FEAT_CFG = FeatureConfig(
    mode=1,
    remove_correlated_features=False,
    scaler_type_features="rank",
    scaler_type_labels="rank",
)

OUT_CFG = OutputConfig(
    out_dir=str(OUT_DIR),
    run_id="ablation",
    verbose=False,
    save_model=False,
    save_scaled_csv=False,
    save_predictions_csv=False,
    save_plots=False,
    save_features_csv=False,
    save_scaler=False,
)


def train_and_eval(
    X_train: np.ndarray,
    y_train_s: pd.Series,
    X_test: np.ndarray,
    y_test_s: pd.Series,
    train_df: pd.DataFrame,
    groups_train: pd.Series,
    aligners_train: pd.Series,
    groups_test: pd.Series,
    file_codes_test: pd.Series,
) -> dict:
    tf.keras.backend.clear_session()  # reset TF state — guarantees fresh model each run
    trainer = Trainer(OUT_CFG)
    res = trainer.fit_predict(
        X_train=X_train,
        y_train=y_train_s,
        X_test=X_test,
        y_test=y_test_s,
        train_cfg=TRAIN_CFG,
        train_df=train_df,
        groups_train=groups_train,
        aligners_train=aligners_train,
    )
    corr = per_msa_correlations(groups_test, y_test_s, res["y_pred"], top_k=TRAIN_CFG.top_k)
    top50 = top50_percentage(groups_test, file_codes_test, y_test_s, res["y_pred"], top_n=50)
    return {
        "test_loss": res["test_loss"],    # primary: custom_mse on dseq_from_true
        "val_loss": res["val_loss"],
        "pearson_r": res["pearson_r"],
        **corr,
        "top50_percentage": top50,
    }


def plot_bar(ablation_df: pd.DataFrame, baseline_loss: float, out_path: Path) -> None:
    ablation_df = ablation_df.sort_values("importance", ascending=False).reset_index(drop=True)
    colors = ["#d62728" if x > 0 else "#2ca02c" for x in ablation_df["importance"]]

    fig, ax = plt.subplots(figsize=(22, 7))
    ax.bar(range(len(ablation_df)), ablation_df["importance"], color=colors, width=0.8)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(ablation_df)))
    ax.set_xticklabels(ablation_df["feature_removed"], rotation=90, fontsize=5)
    ax.set_xlabel("Feature removed")
    ax.set_ylabel("Increase in test_loss  (ablated − baseline)")
    ax.set_title(
        f"Feature Importance — Ablation Study  (metric: custom_mse on dseq_from_true)\n"
        f"Baseline test_loss = {baseline_loss:.5f}  |  "
        f"Red = hurts when removed  |  Green = irrelevant / noisy"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_top_bottom(ablation_df: pd.DataFrame, out_path: Path, n: int = 15) -> None:
    top = ablation_df.nlargest(n, "importance")
    bot = ablation_df.nsmallest(n, "importance")
    combined = pd.concat([top, bot]).drop_duplicates()
    combined = combined.sort_values("importance", ascending=True)

    colors = ["#2ca02c" if x <= 0 else "#d62728" for x in combined["importance"]]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(combined)), combined["importance"], color=colors)
    ax.set_yticks(range(len(combined)))
    ax.set_yticklabels(combined["feature_removed"], fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Drop in avg_per_msa_corr")
    ax.set_title(f"Top & Bottom {n} Features")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    print(f"Loading data from: {DATA_FILE}")

    # ── Step 1: replicate the EXACT preprocessing from RegressionExperiment ──
    # This includes: aligner assignment, dedup, taxa balancing (with random_state)
    data_cfg = DataConfig(
        features_file=DATA_FILE,
        true_score_name=TRUE_SCORE,
        test_size=0.2,
        deduplicated=False,
        empirical=False,
        min_rows_per_code_after_dedup=1,
        number_of_msas_threshold_simulated=1,
        number_of_msas_threshold_empirical=1,
        random_state=RANDOM_STATE,
    )

    df = read_features(DATA_FILE)
    df = DatasetPreprocessor(data_cfg).preprocess(df)

    # ── Step 2: same train/test split as experiment.py ────────────────────────
    # Split by FAMILY (code1), same test_size and random_state as original model
    codes = df[GROUP_COL].unique()
    train_codes, test_codes = train_test_split(
        codes, test_size=data_cfg.test_size, random_state=RANDOM_STATE
    )
    train_df = df[df[GROUP_COL].isin(train_codes)].copy()
    test_df  = df[df[GROUP_COL].isin(test_codes)].copy()

    # Save split for verification
    split_path = OUT_DIR / "train_test_split.txt"
    with open(split_path, "w") as f:
        f.write(f"Total families after preprocessing: {len(codes)}\n")
        f.write(f"Train families: {len(train_codes)}\n")
        f.write(f"Test families:  {len(test_codes)}\n")
        f.write(f"Train MSAs: {len(train_df)}\n")
        f.write(f"Test MSAs:  {len(test_df)}\n")
        f.write(f"random_state: {RANDOM_STATE}\n")
    print(f"Split: {len(train_codes)} train families / {len(test_codes)} test families")
    print(f"       {len(train_df)} train MSAs / {len(test_df)} test MSAs")

    # ── Step 3: feature selection (mode=1, same as original) ──────────────────
    selector = FeatureSelector(FEAT_CFG, target_col=TRUE_SCORE)
    X_train_df, y_train = selector.select(train_df)
    X_test_df,  y_test  = selector.select(test_df)
    feature_cols = list(X_train_df.columns)
    print(f"Features: {len(feature_cols)}")

    groups_train    = train_df[GROUP_COL]
    groups_test     = test_df[GROUP_COL]
    aligners_train  = train_df[ALIGNER_COL]
    file_codes_test = test_df[CODE_COL]

    # ── Step 4: rank-scale features (fit on train only, same as original) ─────
    feat_scaler = FeatureScaler(FEAT_CFG)
    X_train_arr, X_test_arr = feat_scaler.fit_transform_X(train_df, test_df, X_train_df, X_test_df)

    # ── Step 5: rank-scale labels ─────────────────────────────────────────────
    y_train_s, y_test_s = feat_scaler.transform_y(y_train, y_test, groups_train, groups_test)

    # Cast to float64 — same as experiment.py line 66-67
    y_train_s = y_train_s.astype("float64")
    y_test_s  = y_test_s.astype("float64")

    print()

    records: list[dict] = []

    # ── baseline ─────────────────────────────────────────────────────────────
    print("=== BASELINE (all features) ===")
    m = train_and_eval(X_train_arr, y_train_s, X_test_arr, y_test_s,
                       train_df, groups_train, aligners_train, groups_test, file_codes_test)
    print(f"  avg_per_msa_corr={m['avg_per_msa_corr']:.4f}  top50={m['top50_percentage']:.1f}%\n")
    baseline_loss = m["test_loss"]
    baseline_corr = m["avg_per_msa_corr"]
    records.append({"feature_removed": "BASELINE", **m})

    # ── ablation loop ─────────────────────────────────────────────────────────
    for i, feat in enumerate(feature_cols):
        feat_idx = feature_cols.index(feat)
        X_tr = np.delete(X_train_arr, feat_idx, axis=1)
        X_te = np.delete(X_test_arr,  feat_idx, axis=1)

        m = train_and_eval(X_tr, y_train_s, X_te, y_test_s,
                           train_df, groups_train, aligners_train, groups_test, file_codes_test)
        loss_increase = m["test_loss"] - baseline_loss   # positive = feature was useful
        print(f"[{i+1:>3}/{len(feature_cols)}] -{feat:<55} loss={m['test_loss']:.5f}  Δloss={loss_increase:+.5f}")
        records.append({"feature_removed": feat, **m})

    # ── save CSV ──────────────────────────────────────────────────────────────
    df_results = pd.DataFrame(records)
    csv_path = OUT_DIR / "ablation_results.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # ── compute importance and plot ───────────────────────────────────────────
    ablation_df = df_results[df_results["feature_removed"] != "BASELINE"].copy()
    # importance = how much the loss INCREASES when the feature is removed
    # positive → feature was useful; negative → removing it helped (feature was noise)
    ablation_df["importance"] = ablation_df["test_loss"] - baseline_loss

    plot_bar(ablation_df, baseline_loss, OUT_DIR / "ablation_importance_bar.png")
    plot_top_bottom(ablation_df, OUT_DIR / "ablation_top_bottom_15.png", n=15)

    # ── summary ───────────────────────────────────────────────────────────────
    top10 = ablation_df.nlargest(10, "importance")[["feature_removed", "importance", "test_loss", "avg_per_msa_corr"]]
    bot10 = ablation_df.nsmallest(10, "importance")[["feature_removed", "importance", "test_loss", "avg_per_msa_corr"]]

    print("\n── Top 10 most important features (biggest loss increase when removed) ──")
    print(top10.to_string(index=False))
    print("\n── Top 10 least important / noisy features ──")
    print(bot10.to_string(index=False))

    summary_path = OUT_DIR / "ablation_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"BASELINE test_loss (custom_mse on dseq_from_true): {baseline_loss:.6f}\n")
        f.write(f"BASELINE avg_per_msa_corr: {baseline_corr:.6f}\n\n")
        f.write("Top 10 most important:\n")
        f.write(top10.to_string(index=False))
        f.write("\n\nTop 10 least important:\n")
        f.write(bot10.to_string(index=False))
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
