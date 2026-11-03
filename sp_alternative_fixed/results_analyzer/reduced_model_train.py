"""
Standalone experiment: train a fresh model on 31 cluster representatives only.

Same architecture as the pretrained model (153→64→128→64→512→1).
Input size changed to 31. Trained from scratch on features_23410.csv.
80/20 train/test split. Nothing existing is overwritten.

Outputs saved to: results_analyzer/ablation_output/reduced_experiment/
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
from dl_model.pipeline.pretrained_predictor import _load_scaler, _load_model

FEATURES_CSV  = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
MODEL_PATH    = PROJECT_ROOT / "dl_model/input/orthomam_model2/regressor_model_0_mode1_dseq_from_true.keras"
SCALER_PATH   = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
CLUSTER_CSV   = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "cluster_assignments.csv"
OUT_DIR       = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "reduced_experiment"
TRUE_SCORE    = "dseq_from_true"
TEST_SIZE     = 0.20
SEED          = 42
EPOCHS        = 150
BATCH_SIZE    = 64


def build_model(n_inputs: int) -> tf.keras.Model:
    """Same architecture as pretrained model, just different input size."""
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    # ── Load & scale all 153 features ────────────────────────────────────────
    print("Loading features...")
    df_raw   = read_features(str(FEATURES_CSV))
    data_cfg = DataConfig(features_file=str(FEATURES_CSV),
                          true_score_name=TRUE_SCORE,
                          test_size=0.0, predict_mode=True)
    df       = DatasetPreprocessor(data_cfg).preprocess(df_raw)
    scaler   = _load_scaler(str(SCALER_PATH), "rank")
    X_full   = scaler.transform(df).astype("float32")
    feat_names = list(scaler.feature_names)
    y        = df[TRUE_SCORE].values.astype("float32")
    print(f"  {len(feat_names)} features | {len(y)} samples")

    # ── Select 31 representatives ────────────────────────────────────────────
    clusters  = pd.read_csv(CLUSTER_CSV)
    reps      = (clusters.sort_values("z_combined", ascending=False)
                         .groupby("cluster").first()
                         .reset_index()[["cluster","feature_name","z_combined"]]
                         .sort_values("z_combined", ascending=False))
    rep_names = [f for f in reps["feature_name"].tolist() if f in feat_names]
    rep_idx   = [feat_names.index(f) for f in rep_names]
    X_31      = X_full[:, rep_idx]
    print(f"  Using {len(rep_names)} cluster representatives")

    # ── Train/test split (same for both models) ───────────────────────────────
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)

    X_full_tr, X_full_te = X_full[tr_idx], X_full[te_idx]
    X_31_tr,   X_31_te   = X_31[tr_idx],   X_31[te_idx]
    y_tr,      y_te       = y[tr_idx],      y[te_idx]
    print(f"  Train: {len(tr_idx)} | Test: {len(te_idx)}")

    # ── Baseline: pretrained 153-feature model on test set ────────────────────
    print("\nEvaluating pretrained model (153 features)...")
    pretrained = _load_model(str(MODEL_PATH))
    y_base = pretrained.predict(X_full_te, verbose=0).flatten()
    r_base, _ = pearsonr(y_te, y_base)
    sr_base, _ = spearmanr(y_te, y_base)
    print(f"  Pretrained — Pearson r = {r_base:.4f}  Spearman = {sr_base:.4f}")

    # ── Train new model on 31 features ───────────────────────────────────────
    print(f"\nTraining new model ({len(rep_names)} features, {EPOCHS} epochs)...")
    model_31 = build_model(len(rep_names))
    model_31.summary(print_fn=lambda x: None)  # suppress

    cb = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=20,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=8, verbose=0),
    ]
    history = model_31.fit(
        X_31_tr, y_tr,
        validation_data=(X_31_te, y_te),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=cb, verbose=1,
    )

    # ── Evaluate new model ────────────────────────────────────────────────────
    y_new = model_31.predict(X_31_te, verbose=0).flatten()
    r_new, _ = pearsonr(y_te, y_new)
    sr_new, _ = spearmanr(y_te, y_new)
    mae_base  = np.abs(y_te - y_base).mean()
    mae_new   = np.abs(y_te - y_new).mean()
    print(f"\n{'='*55}")
    print(f"RESULTS (test set, n={len(te_idx)})")
    print(f"{'─'*55}")
    print(f"Pretrained  (153 features): Pearson r = {r_base:.4f}  MAE = {mae_base:.4f}")
    print(f"New model   ( {len(rep_names):>2} features): Pearson r = {r_new:.4f}  MAE = {mae_new:.4f}")
    print(f"Drop in r:                              Δr = {r_base - r_new:+.4f}")
    print(f"{'='*55}")

    # ── Save model ────────────────────────────────────────────────────────────
    model_31.save(OUT_DIR / "model_31features.keras")
    pd.DataFrame({"feature_name": rep_names}).to_csv(OUT_DIR / "selected_31_features.csv", index=False)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # training curves
    axes[0].plot(history.history["loss"],     label="Train loss", color="#2980b9")
    axes[0].plot(history.history["val_loss"], label="Val loss",   color="#e74c3c")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE loss")
    axes[0].set_title(f"Training curve — {len(rep_names)}-feature model")
    axes[0].legend(); axes[0].grid(alpha=0.25)

    # scatter: true vs predicted (31-feature model)
    axes[1].scatter(y_te, y_new, alpha=0.3, s=15, color="#27ae60")
    mn, mx = y_te.min(), y_te.max()
    axes[1].plot([mn, mx], [mn, mx], "k--", linewidth=1, alpha=0.5)
    axes[1].set_xlabel("True score"); axes[1].set_ylabel("Predicted score")
    axes[1].set_title(f"New model ({len(rep_names)} features)  r={r_new:.4f}")
    axes[1].grid(alpha=0.2)

    # comparison bar
    ax = axes[2]
    bars = ax.bar(
        [f"Pretrained\n(153 features)", f"New model\n({len(rep_names)} features)"],
        [r_base, r_new],
        color=["#2980b9", "#27ae60" if r_new >= r_base - 0.02 else "#e67e22"],
        width=0.5, alpha=0.85,
    )
    ax.set_ylim(max(0, min(r_base, r_new) - 0.1), 1.0)
    for bar, val in zip(bars, [r_base, r_new]):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                f"r = {val:.4f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("Pearson r (test set)"); ax.set_title("Performance comparison")
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(r_base, color="#2980b9", linewidth=1, linestyle="--", alpha=0.5)

    verdict = ("negligible" if abs(r_base - r_new) < 0.01
               else "acceptable" if abs(r_base - r_new) < 0.03
               else "significant")
    plt.suptitle(
        f"Feature reduction: 153 → {len(rep_names)} cluster representatives\n"
        f"Pearson r: {r_base:.4f} → {r_new:.4f}  (Δ={r_base-r_new:+.4f}, {verdict})",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "reduced_vs_full.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: reduced_experiment/reduced_vs_full.png")


if __name__ == "__main__":
    main()
