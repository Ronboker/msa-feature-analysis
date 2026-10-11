"""
Ablation study using the pre-trained model — no retraining.
For each feature: zeros its row in the first Dense layer weights,
runs inference on the extracted features (23410+348262), measures Pearson r drop.

Outputs:
  feature_list.csv          — numbered list of all 153 features
  baseline_predictions.csv  — predicted score per MSA (no ablation)
  ablated_predictions.csv   — predicted score per MSA for each ablated feature (wide format)
  ablation_summary.csv      — per-feature Pearson r + delta, sorted by impact
  ablation_weight_zeroing.png — bar chart of top 30 most impactful features
  ablation_detailed.png     — scatter: baseline vs ablated predictions for top 6 features
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.config.config import DataConfig, FeatureConfig
from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.data_processing.features_selector import FeatureSelector
from dl_model.pipeline.pretrained_predictor import _load_scaler, _load_model

FEATURES_CSV = PROJECT_ROOT / "example_data" / "features" / "computed_features.csv"
MODEL_PATH   = PROJECT_ROOT / "dl_model/input/orthomam_model2/regressor_model_0_mode1_dseq_from_true.keras"
SCALER_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
OUT_DIR      = PROJECT_ROOT / "results_analyzer" / "ablation_output"
TRUE_SCORE   = "dseq_from_true"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load & preprocess ────────────────────────────────────────────────────
    print("Loading features...")
    df = read_features(str(FEATURES_CSV))
    data_cfg = DataConfig(
        features_file=str(FEATURES_CSV),
        true_score_name=TRUE_SCORE,
        test_size=0.0,
        predict_mode=True,
    )
    df = DatasetPreprocessor(data_cfg).preprocess(df)

    feat_cfg = FeatureConfig(mode=1)
    selector = FeatureSelector(feat_cfg, target_col=TRUE_SCORE)
    _, y = selector.select(df)

    print("Loading scaler + scaling features...")
    scaler = _load_scaler(str(SCALER_PATH), "rank")
    X_scaled = scaler.transform(df).astype("float64")
    feature_names = scaler.feature_names

    n_features = len(feature_names)
    n_rows = X_scaled.shape[0]
    print(f"Features: {n_features}, Rows: {n_rows}")

    # ── Save numbered feature list ───────────────────────────────────────────
    feat_list_df = pd.DataFrame({
        "feature_idx": range(1, n_features + 1),
        "feature_name": feature_names,
    })
    feat_list_df.to_csv(OUT_DIR / "feature_list.csv", index=False)
    print(f"Saved: feature_list.csv ({n_features} features)")

    # ── Load model ───────────────────────────────────────────────────────────
    print("Loading model...")
    model = _load_model(str(MODEL_PATH))

    first_dense = next(
        (l for l in model.layers if isinstance(l, tf.keras.layers.Dense)), None
    )
    if first_dense is None:
        raise RuntimeError("No Dense layer found in model")
    print(f"First Dense layer: {first_dense.name}")

    W_orig, b_orig = first_dense.get_weights()

    # ── Baseline predictions ─────────────────────────────────────────────────
    y_pred_base = model.predict(X_scaled, verbose=0).reshape(-1)
    base_r = float(pearsonr(y.values, y_pred_base)[0])
    print(f"Baseline Pearson r: {base_r:.4f}")

    # identifiers per row
    code_col  = df["code"].values  if "code"  in df.columns else np.arange(n_rows)
    group_col = df["code1"].values if "code1" in df.columns else np.zeros(n_rows)

    baseline_df = pd.DataFrame({
        "family":          group_col,
        "msa_code":        code_col,
        "true_score":      y.values,
        "predicted_score": y_pred_base,
    })
    baseline_df.to_csv(OUT_DIR / "baseline_predictions.csv", index=False)
    print("Saved: baseline_predictions.csv")

    # ── Ablation loop ────────────────────────────────────────────────────────
    records = []
    all_preds = {"family": group_col, "msa_code": code_col, "baseline": y_pred_base}

    for i, feat in enumerate(feature_names):
        W_new = W_orig.copy()
        W_new[i, :] = 0.0
        first_dense.set_weights([W_new, b_orig])

        y_pred = model.predict(X_scaled, verbose=0).reshape(-1)
        r = float(pearsonr(y.values, y_pred)[0])
        records.append({
            "feature_idx":  i + 1,
            "feature_name": feat,
            "pearson_r":    r,
            "delta":        r - base_r,
        })
        all_preds[f"no_{feat}"] = y_pred

        first_dense.set_weights([W_orig, b_orig])

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{n_features}")

    # ── Save ablation summary (sorted by impact) ─────────────────────────────
    summary_df = pd.DataFrame(records).sort_values("delta")
    summary_df.to_csv(OUT_DIR / "ablation_summary.csv", index=False)
    print("Saved: ablation_summary.csv")

    # ── Save wide predictions table ──────────────────────────────────────────
    ablated_df = pd.DataFrame(all_preds)
    ablated_df.to_csv(OUT_DIR / "ablated_predictions.csv", index=False)
    print("Saved: ablated_predictions.csv")

    # ── Plot 1: bar chart top 30 ─────────────────────────────────────────────
    top30 = summary_df.head(30)
    fig, ax = plt.subplots(figsize=(11, 13))
    colors = ["#8B0000" if d < -0.01 else "#CC2222" if d < -0.005 else "#E05555"
              for d in top30["delta"]]
    bars = ax.barh(
        [f"[{r.feature_idx}] {r.feature_name}" for r in top30.itertuples()],
        top30["delta"],
        color=colors,
    )
    for bar, row in zip(bars, top30.itertuples()):
        ax.text(bar.get_width() - 0.0002, bar.get_y() + bar.get_height() / 2,
                f"{row.delta:.4f}", va="center", ha="right", fontsize=7, color="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Δ Pearson r vs baseline", fontsize=11)
    ax.set_title(
        f"Top 30 most impactful features (weight zeroing)\n"
        f"Baseline r = {base_r:.4f}  |  {n_features} features checked  |  {n_rows} MSAs",
        fontsize=11,
    )
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ablation_weight_zeroing.png", dpi=150)
    plt.close()
    print("Saved: ablation_weight_zeroing.png")

    # ── Plot 2: scatter baseline vs ablated for top 6 features ───────────────
    top6 = summary_df.head(6)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for ax, row in zip(axes, top6.itertuples()):
        col_name = f"no_{row.feature_name}"
        ablated_pred = ablated_df[col_name].values
        ax.scatter(y_pred_base, ablated_pred, alpha=0.3, s=5, color="steelblue")
        lim = [min(y_pred_base.min(), ablated_pred.min()),
               max(y_pred_base.max(), ablated_pred.max())]
        ax.plot(lim, lim, "k--", linewidth=0.8)
        ax.set_xlabel("Baseline prediction", fontsize=9)
        ax.set_ylabel("Ablated prediction", fontsize=9)
        ax.set_title(
            f"[{row.feature_idx}] {row.feature_name}\n"
            f"r: {base_r:.4f} → {row.pearson_r:.4f}  (Δ={row.delta:.4f})",
            fontsize=8,
        )

    plt.suptitle(
        f"Baseline vs ablated predictions — top 6 most impactful features\n"
        f"({n_rows} MSAs from 23410 + 348262)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ablation_detailed.png", dpi=150)
    plt.close()
    print("Saved: ablation_detailed.png")

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Baseline Pearson r = {base_r:.4f}  |  {n_features} features checked")
    print(f"{'='*60}")
    print("\nTop 15 most impactful features (largest drop when removed):")
    print(summary_df.head(15).to_string(index=False))
    print(f"\nBottom 5 (least impactful):")
    print(summary_df.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
