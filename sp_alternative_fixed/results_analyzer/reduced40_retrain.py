"""
Retrain DL model from scratch: 153 features vs 40 cluster representatives.
Same architecture, same train/test split, same hyperparameters as noisy_removal_test.py.

Model A: 153 features (all clean MSA features)
Model B:  40 features (cluster representatives, imputation-scored)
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

FEATURES_CSV = PROJECT_ROOT / "example_data/features/features_23410.csv"
SCALER_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
REPS_CSV     = PROJECT_ROOT / "results_analyzer/ablation_output/reduced_pipeline_imputation/imputation_cluster_reps.csv"
OUT_DIR      = PROJECT_ROOT / "results_analyzer/ablation_output/reduced40_retrain"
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

    # ── Load 40 cluster representatives ──────────────────────────────────────
    reps = pd.read_csv(REPS_CSV)
    feat40 = reps["representative"].tolist()
    print(f"40 cluster representatives loaded.")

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

    # 40-feature index
    keep_idx = [feat_names.index(f) for f in feat40 if f in feat_names]
    keep_names = [feat_names[i] for i in keep_idx]
    print(f"  Model A: {len(feat_names)} features")
    print(f"  Model B: {len(keep_idx)} features (40 cluster reps)")

    # ── Same train/test split ─────────────────────────────────────────────────
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)

    X_A_tr, X_A_te = X_all[tr_idx], X_all[te_idx]
    X_B_tr = X_all[tr_idx][:, keep_idx]
    X_B_te = X_all[te_idx][:, keep_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]
    print(f"  Train: {len(tr_idx)} | Test: {len(te_idx)}")

    # ── Train both models ─────────────────────────────────────────────────────
    model_A, hist_A, y_pred_A, r_A, sr_A, mae_A = train_and_eval(
        X_A_tr, X_A_te, y_tr, y_te, "Model A (153 features)")
    model_B, hist_B, y_pred_B, r_B, sr_B, mae_B = train_and_eval(
        X_B_tr, X_B_te, y_tr, y_te, "Model B (40 cluster reps)")

    # ── Summary ───────────────────────────────────────────────────────────────
    delta_r   = r_B - r_A
    delta_mae = mae_B - mae_A
    pct_feat  = 100 * (1 - len(keep_idx) / len(feat_names))
    verdict   = ("IMPROVED"   if delta_r >  0.005 else
                 "DEGRADED"   if delta_r < -0.005 else "NO CHANGE")
    print(f"\n{'='*60}")
    print(f"Model A (153 features):        Pearson r = {r_A:.4f}  MAE = {mae_A:.4f}")
    print(f"Model B ( 40 cluster reps):    Pearson r = {r_B:.4f}  MAE = {mae_B:.4f}")
    print(f"Δr (B − A):                    {delta_r:+.4f}   → {verdict}")
    print(f"ΔMAE (B − A):                  {delta_mae:+.4f}")
    print(f"Feature reduction:             153 → 40  ({pct_feat:.1f}% removed)")
    print(f"{'='*60}")
    if verdict == "IMPROVED":
        print("→ 40 cluster reps OUTPERFORM all 153 features.")
        print("  The removed features were pure redundancy/noise.")
    elif verdict == "DEGRADED":
        print(f"→ 40 features DEGRADE the model by Δr={delta_r:+.4f}.")
        print(f"  The clustering removed features that carried marginal signal.")
    else:
        print("→ No meaningful difference. 73.9% of features are safely removable.")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Row 0: training curves
    for ax, hist, label, color in [
        (axes[0, 0], hist_A, f"Model A — 153 features  (r={r_A:.4f})", "#2980b9"),
        (axes[0, 1], hist_B, f"Model B — 40 features   (r={r_B:.4f})", "#27ae60" if delta_r >= -0.005 else "#e74c3c"),
    ]:
        ax.plot(hist.history["loss"],     color=color, label="Train loss", linewidth=1.5)
        ax.plot(hist.history["val_loss"], color=color, label="Val loss",
                linewidth=1.5, linestyle="--")
        ax.set_xlabel("Epoch"); ax.set_ylabel("MSE loss")
        ax.set_title(label, fontsize=11)
        ax.legend(fontsize=9); ax.grid(alpha=0.25)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)

    # Summary bar
    ax_bar = axes[0, 2]
    bar_labels = ["Model A\n(153 features)", "Model B\n(40 reps\n−73.9%)"]
    bar_vals   = [r_A, r_B]
    bar_colors = ["#2980b9", "#27ae60" if delta_r >= -0.005 else "#e74c3c"]
    bars = ax_bar.bar(bar_labels, bar_vals, color=bar_colors, width=0.45, alpha=0.85)
    ax_bar.set_ylim(max(0, min(r_A, r_B) - 0.15), 1.0)
    for bar, val in zip(bars, bar_vals):
        ax_bar.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                    f"r = {val:.4f}", ha="center", fontsize=13, fontweight="bold")
    ax_bar.axhline(r_A, color="#2980b9", linewidth=1, linestyle="--", alpha=0.4)
    ax_bar.set_ylabel("Pearson r (test set)", fontsize=12)
    ax_bar.set_title(f"Feature reduction: 153 → 40\nΔr = {delta_r:+.4f}  [{verdict}]",
                     fontsize=12)
    ax_bar.grid(axis="y", alpha=0.3)
    for sp in ["top","right"]: ax_bar.spines[sp].set_visible(False)

    # Row 1: scatter true vs predicted
    for ax, y_pred, r_val, label, color in [
        (axes[1, 0], y_pred_A, r_A, f"Model A (153 feat)  r={r_A:.4f}", "#2980b9"),
        (axes[1, 1], y_pred_B, r_B, f"Model B (40 reps)   r={r_B:.4f}",
         "#27ae60" if delta_r >= -0.005 else "#e74c3c"),
    ]:
        ax.scatter(y_te, y_pred, alpha=0.35, s=18, color=color, rasterized=True)
        mn, mx = y_te.min(), y_te.max()
        ax.plot([mn, mx], [mn, mx], "k--", linewidth=1, alpha=0.4)
        ax.set_xlabel("True score (dseq_from_true)", fontsize=10)
        ax.set_ylabel("Predicted score", fontsize=10)
        ax.set_title(label, fontsize=11); ax.grid(alpha=0.2)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)

    # Residuals comparison
    ax_res = axes[1, 2]
    res_A = y_pred_A - y_te
    res_B = y_pred_B - y_te
    ax_res.hist(res_A, bins=40, alpha=0.55, color="#2980b9",
                label=f"Model A  σ={res_A.std():.4f}", density=True)
    ax_res.hist(res_B, bins=40, alpha=0.55,
                color="#27ae60" if delta_r >= -0.005 else "#e74c3c",
                label=f"Model B  σ={res_B.std():.4f}", density=True)
    ax_res.axvline(0, color="black", linewidth=1)
    ax_res.set_xlabel("Residual  (predicted − true)", fontsize=10)
    ax_res.set_ylabel("Density", fontsize=10)
    ax_res.set_title("Residual distribution comparison", fontsize=11)
    ax_res.legend(fontsize=10); ax_res.grid(alpha=0.2)
    for sp in ["top","right"]: ax_res.spines[sp].set_visible(False)

    plt.suptitle(
        f"DL Retrain: 153 features  vs  40 cluster representatives\n"
        f"Model A r={r_A:.4f}   Model B r={r_B:.4f}   Δr={delta_r:+.4f}  [{verdict}]   "
        f"Feature reduction: 73.9%",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "reduced40_retrain_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: reduced40_retrain/reduced40_retrain_results.png")


if __name__ == "__main__":
    main()
