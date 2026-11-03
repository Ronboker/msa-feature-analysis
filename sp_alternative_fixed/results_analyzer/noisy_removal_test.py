"""
Retrain-from-scratch experiment: does removing 26 consensus_noisy features improve performance?

Model A: all 153 features  (baseline retrained)
Model B: 127 features      (minus the 26 consensus_noisy features)

Same architecture, same train/test split, same hyperparameters for fair comparison.
Outputs saved to: results_analyzer/ablation_output/noisy_removal/
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler

FEATURES_CSV = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
SCALER_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
REC_CSV      = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "feature_recommendation.csv"
OUT_DIR      = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "noisy_removal"
TRUE_SCORE   = "dseq_from_true"

TEST_SIZE  = 0.20
SEED       = 42
EPOCHS     = 200
BATCH_SIZE = 64


def build_model(n_inputs: int) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(n_inputs,))
    x = tf.keras.layers.Dense(64)(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.PReLU()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(128)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.PReLU()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(64)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.PReLU()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Dense(512)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.PReLU()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    out = tf.keras.layers.Dense(1)(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model


def train_and_eval(X_tr, X_te, y_tr, y_te, label):
    tf.random.set_seed(SEED)
    np.random.seed(SEED)
    model = build_model(X_tr.shape[1])
    cb = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=25,
                                         restore_best_weights=True, verbose=0),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=10, verbose=0),
    ]
    print(f"\nTraining {label} ({X_tr.shape[1]} features)...")
    history = model.fit(X_tr, y_tr,
                        validation_data=(X_te, y_te),
                        epochs=EPOCHS, batch_size=BATCH_SIZE,
                        callbacks=cb, verbose=0)
    epochs_run = len(history.history["loss"])
    y_pred = model.predict(X_te, verbose=0).flatten()
    r,  _  = pearsonr(y_te, y_pred)
    sr, _  = spearmanr(y_te, y_pred)
    mae    = np.abs(y_te - y_pred).mean()
    print(f"  Stopped at epoch {epochs_run}  |  Pearson r = {r:.4f}  |  Spearman = {sr:.4f}  |  MAE = {mae:.4f}")
    return model, history, y_pred, r, sr, mae


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load noisy feature list ───────────────────────────────────────────────
    rec = pd.read_csv(REC_CSV)
    noisy_features = rec[rec["group"] == "consensus_noisy"]["feature_name"].tolist()
    print(f"Consensus noisy features to remove ({len(noisy_features)}):")
    for f in noisy_features:
        print(f"  {f}")

    # ── Load & scale features ─────────────────────────────────────────────────
    print("\nLoading features...")
    df_raw   = read_features(str(FEATURES_CSV))
    data_cfg = DataConfig(features_file=str(FEATURES_CSV),
                          true_score_name=TRUE_SCORE,
                          test_size=0.0, predict_mode=True)
    df       = DatasetPreprocessor(data_cfg).preprocess(df_raw)
    scaler   = _load_scaler(str(SCALER_PATH), "rank")
    X_all    = scaler.transform(df).astype("float32")
    feat_names = list(scaler.feature_names)
    y        = df[TRUE_SCORE].values.astype("float32")
    print(f"  {len(feat_names)} features | {len(y)} samples")

    # feature indices for model B
    keep_B_names = [f for f in feat_names if f not in set(noisy_features)]
    keep_B_idx   = [feat_names.index(f) for f in keep_B_names]
    print(f"  Model A: {len(feat_names)} features")
    print(f"  Model B: {len(keep_B_names)} features (removed {len(noisy_features)} noisy)")

    # ── Same train/test split for both ───────────────────────────────────────
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)

    X_A_tr, X_A_te = X_all[tr_idx], X_all[te_idx]
    X_B_tr  = X_all[tr_idx][:, keep_B_idx]
    X_B_te  = X_all[te_idx][:, keep_B_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]
    print(f"  Train: {len(tr_idx)} | Test: {len(te_idx)}")

    # ── Train both models ─────────────────────────────────────────────────────
    model_A, hist_A, y_pred_A, r_A, sr_A, mae_A = train_and_eval(
        X_A_tr, X_A_te, y_tr, y_te, "Model A (153 features)")
    model_B, hist_B, y_pred_B, r_B, sr_B, mae_B = train_and_eval(
        X_B_tr, X_B_te, y_tr, y_te, "Model B (127 features)")

    # ── Summary ──────────────────────────────────────────────────────────────
    delta_r   = r_B - r_A
    delta_mae = mae_B - mae_A
    verdict   = ("IMPROVED" if delta_r > 0.005 else
                 "DEGRADED" if delta_r < -0.005 else "NO CHANGE")
    print(f"\n{'='*55}")
    print(f"Model A (153 features): Pearson r = {r_A:.4f}  MAE = {mae_A:.4f}")
    print(f"Model B (127 features): Pearson r = {r_B:.4f}  MAE = {mae_B:.4f}")
    print(f"Delta r (B − A):        {delta_r:+.4f}   → {verdict}")
    print(f"Delta MAE (B − A):      {delta_mae:+.4f}")
    print(f"{'='*55}")
    if verdict == "IMPROVED":
        print("→ Removing 26 noisy features IMPROVED the model.")
        print("  These features were adding noise, not signal.")
    elif verdict == "DEGRADED":
        print("→ Removing 26 noisy features DEGRADED the model.")
        print("  Despite being 'noisy' by importance measures, they carry some useful signal.")
    else:
        print("→ No meaningful difference. The 26 features are effectively neutral when retrained.")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # training curves
    for ax, hist, label, color in [
        (axes[0,0], hist_A, f"Model A — 153 features  (r={r_A:.4f})", "#2980b9"),
        (axes[0,1], hist_B, f"Model B — 127 features  (r={r_B:.4f})", "#27ae60"),
    ]:
        ax.plot(hist.history["loss"],     color=color, label="Train loss", linewidth=1.5)
        ax.plot(hist.history["val_loss"], color=color, label="Val loss",
                linewidth=1.5, linestyle="--")
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE loss")
        ax.set_title(label, fontsize=11)
        ax.legend(fontsize=9); ax.grid(alpha=0.25)

    # scatter: true vs predicted
    for ax, y_pred, r_val, label, color in [
        (axes[1,0], y_pred_A, r_A, f"Model A (153 feat)  r={r_A:.4f}", "#2980b9"),
        (axes[1,1], y_pred_B, r_B, f"Model B (127 feat)  r={r_B:.4f}", "#27ae60"),
    ]:
        ax.scatter(y_te, y_pred, alpha=0.3, s=15, color=color)
        mn, mx = y_te.min(), y_te.max()
        ax.plot([mn, mx], [mn, mx], "k--", linewidth=1, alpha=0.4)
        ax.set_xlabel("True score"); ax.set_ylabel("Predicted score")
        ax.set_title(label, fontsize=11); ax.grid(alpha=0.2)

    plt.suptitle(
        f"Noisy feature removal experiment — retrained from scratch\n"
        f"Model A (all 153): r={r_A:.4f}   Model B (127, −26 noisy): r={r_B:.4f}   Δr={delta_r:+.4f}  [{verdict}]",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "noisy_removal_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: noisy_removal/noisy_removal_results.png")

    # bar summary
    fig2, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        [f"Model A\n(153 features)", f"Model B\n(127 features,\n−26 noisy)"],
        [r_A, r_B],
        color=["#2980b9", "#27ae60" if delta_r >= 0 else "#e74c3c"],
        width=0.45, alpha=0.85,
    )
    ax.set_ylim(max(0, min(r_A, r_B) - 0.15), 1.0)
    for bar, val in zip(bars, [r_A, r_B]):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                f"r = {val:.4f}", ha="center", fontsize=13, fontweight="bold")
    ax.axhline(r_A, color="#2980b9", linewidth=1, linestyle="--", alpha=0.4)
    ax.set_ylabel("Pearson r (test set)", fontsize=12)
    ax.set_title(f"Did removing 26 noisy features help? → {verdict}\n(Δr = {delta_r:+.4f})",
                 fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "noisy_removal_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: noisy_removal/noisy_removal_bar.png")


if __name__ == "__main__":
    main()
