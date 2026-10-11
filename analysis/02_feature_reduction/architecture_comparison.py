"""
Architecture comparison: RF vs DL × 153 features vs 40 cluster reps.

All 4 models trained on identical train/test split (SEED=42, TEST_SIZE=0.20).
Same rank-scaled features from the pretrained scaler.

2×2 grid:
  ┌──────────────┬────────────┬────────────┐
  │              │ 153 feat   │  40 feat   │
  ├──────────────┼────────────┼────────────┤
  │ RF           │   A        │   B        │
  │ DL (retrain) │   C        │   D        │
  └──────────────┴────────────┴────────────┘
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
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
OUT_DIR      = PROJECT_ROOT / "results_analyzer/ablation_output/architecture_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TRUE_SCORE   = "dseq_from_true"

TEST_SIZE  = 0.20
SEED       = 42
DL_EPOCHS  = 200
BATCH_SIZE = 64
RF_TREES   = 300


# ── DL architecture (same as noisy_removal_test) ──────────────────────────────
def build_dl(n_inputs: int) -> tf.keras.Model:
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


def train_dl(X_tr, X_te, y_tr, y_te, label):
    tf.random.set_seed(SEED); np.random.seed(SEED)
    model = build_dl(X_tr.shape[1])
    cb = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=25,
                                         restore_best_weights=True, verbose=0),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=10, verbose=0),
    ]
    print(f"  Training DL {label} ({X_tr.shape[1]} features)...")
    hist = model.fit(X_tr, y_tr, validation_data=(X_te, y_te),
                     epochs=DL_EPOCHS, batch_size=BATCH_SIZE,
                     callbacks=cb, verbose=0)
    y_hat = model.predict(X_te, verbose=0).flatten()
    r, _  = pearsonr(y_te, y_hat)
    rho,_ = spearmanr(y_te, y_hat)
    mae   = np.abs(y_te - y_hat).mean()
    ep    = len(hist.history["loss"])
    print(f"    Epochs={ep}  r={r:.4f}  Spearman={rho:.4f}  MAE={mae:.4f}")
    return y_hat, r, rho, mae, hist


def train_rf(X_tr, X_te, y_tr, y_te, label):
    np.random.seed(SEED)
    print(f"  Training RF {label} ({X_tr.shape[1]} features)...")
    rf = RandomForestRegressor(n_estimators=RF_TREES, max_features=0.5,
                               random_state=SEED, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    y_hat = rf.predict(X_te)
    r, _  = pearsonr(y_te, y_hat)
    rho,_ = spearmanr(y_te, y_hat)
    mae   = np.abs(y_te - y_hat).mean()
    print(f"    r={r:.4f}  Spearman={rho:.4f}  MAE={mae:.4f}")
    return y_hat, r, rho, mae, rf


# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
df_raw = read_features(str(FEATURES_CSV))
cfg    = DataConfig(features_file=str(FEATURES_CSV), true_score_name=TRUE_SCORE,
                    test_size=0.0, predict_mode=True)
df     = DatasetPreprocessor(cfg).preprocess(df_raw)
scaler = _load_scaler(str(SCALER_PATH), "rank")
X_all  = scaler.transform(df).astype("float32")
feat_names = list(scaler.feature_names)
y      = df[TRUE_SCORE].values.astype("float32")

reps      = pd.read_csv(REPS_CSV)
feat40    = reps["representative"].tolist()
keep_idx  = [feat_names.index(f) for f in feat40 if f in feat_names]

print(f"  {len(feat_names)} features | {len(y)} samples | 40 reps selected")

# ── Identical split ───────────────────────────────────────────────────────────
idx = np.arange(len(y))
tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)

X153_tr, X153_te = X_all[tr_idx],              X_all[te_idx]
X40_tr,  X40_te  = X_all[tr_idx][:, keep_idx], X_all[te_idx][:, keep_idx]
y_tr,    y_te    = y[tr_idx],                   y[te_idx]

print(f"  Train: {len(y_tr)} | Test: {len(y_te)}\n")

# ── Train all 4 models ────────────────────────────────────────────────────────
print("=" * 55)
print("RF models")
print("=" * 55)
rf153_hat, rf153_r, rf153_rho, rf153_mae, rf153 = train_rf(X153_tr, X153_te, y_tr, y_te, "(153)")
rf40_hat,  rf40_r,  rf40_rho,  rf40_mae,  rf40  = train_rf(X40_tr,  X40_te,  y_tr, y_te, "( 40)")

print("\n" + "=" * 55)
print("DL models")
print("=" * 55)
dl153_hat, dl153_r, dl153_rho, dl153_mae, dl153_hist = train_dl(X153_tr, X153_te, y_tr, y_te, "(153)")
dl40_hat,  dl40_r,  dl40_rho,  dl40_mae,  dl40_hist  = train_dl(X40_tr,  X40_te,  y_tr, y_te, "( 40)")

# ── Summary table ─────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"{'MODEL':<28} {'Features':>9} {'Pearson r':>10} {'Spearman ρ':>11} {'MAE':>8}")
print(f"{'─'*65}")
rows = [
    ("RF",          153, rf153_r, rf153_rho, rf153_mae),
    ("RF",           40, rf40_r,  rf40_rho,  rf40_mae),
    ("DL (retrain)", 153, dl153_r, dl153_rho, dl153_mae),
    ("DL (retrain)",  40, dl40_r,  dl40_rho,  dl40_mae),
]
for name, nf, r, rho, mae in rows:
    print(f"  {name:<26} {nf:>9} {r:>10.4f} {rho:>11.4f} {mae:>8.4f}")
print(f"{'─'*65}")
print(f"  RF   Δr (40−153):  {rf40_r - rf153_r:+.4f}")
print(f"  DL   Δr (40−153):  {dl40_r - dl153_r:+.4f}")
print(f"  153  Δr (DL−RF):   {dl153_r - rf153_r:+.4f}")
print(f"  40   Δr (DL−RF):   {dl40_r - rf40_r:+.4f}")
print(f"{'='*65}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE
# ─────────────────────────────────────────────────────────────────────────────
COLOR = {
    "RF-153":  "#1a5276",
    "RF-40":   "#5dade2",
    "DL-153":  "#922b21",
    "DL-40":   "#f1948a",
}
LABEL = {
    "RF-153": f"RF  153 feat  r={rf153_r:.4f}",
    "RF-40":  f"RF   40 feat  r={rf40_r:.4f}",
    "DL-153": f"DL  153 feat  r={dl153_r:.4f}",
    "DL-40":  f"DL   40 feat  r={dl40_r:.4f}",
}

fig = plt.figure(figsize=(22, 17))
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.38)

# ── Row 0: 4 scatter plots (true vs predicted) ───────────────────────────────
configs = [
    ("RF-153",  rf153_hat), ("RF-40",  rf40_hat),
    ("DL-153",  dl153_hat), ("DL-40",  dl40_hat),
]
for col, (key, y_hat) in enumerate(configs):
    ax = fig.add_subplot(gs[0, col])
    ax.scatter(y_te, y_hat, alpha=0.35, s=14, color=COLOR[key], rasterized=True)
    mn, mx = float(y_te.min()), float(y_te.max())
    ax.plot([mn, mx], [mn, mx], "k--", linewidth=1, alpha=0.4)
    ax.set_xlabel("True", fontsize=9); ax.set_ylabel("Predicted", fontsize=9)
    ax.set_title(LABEL[key], fontsize=10, fontweight="bold", color=COLOR[key])
    ax.grid(alpha=0.2)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)

# ── Row 1, col 0-1: bar chart 2×2 ─────────────────────────────────────────────
ax_bar = fig.add_subplot(gs[1, :2])
keys   = ["RF-153", "RF-40", "DL-153", "DL-40"]
vals   = [rf153_r,  rf40_r,  dl153_r,  dl40_r]
maes   = [rf153_mae, rf40_mae, dl153_mae, dl40_mae]
xlabels = ["RF\n153 feat", "RF\n40 feat", "DL\n153 feat", "DL\n40 feat"]
bars = ax_bar.bar(xlabels, vals, color=[COLOR[k] for k in keys],
                  width=0.5, alpha=0.88)
ax_bar.set_ylim(max(0, min(vals) - 0.18), 1.0)
ax_bar.set_ylabel("Pearson r  (test set)", fontsize=11)
ax_bar.set_title("Pearson r — all 4 models", fontsize=12, fontweight="bold")
for bar, val, mae in zip(bars, vals, maes):
    ax_bar.text(bar.get_x() + bar.get_width()/2, val + 0.004,
                f"r={val:.4f}\nMAE={mae:.4f}", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold")
# draw bracket annotations for Δr
y_annot = max(vals) + 0.07
for (x1, x2, delta, label) in [
    (0, 1, rf40_r  - rf153_r, f"Δr={rf40_r-rf153_r:+.4f}"),
    (2, 3, dl40_r  - dl153_r, f"Δr={dl40_r-dl153_r:+.4f}"),
    (0, 2, dl153_r - rf153_r, f"Δr={dl153_r-rf153_r:+.4f}"),
    (1, 3, dl40_r  - rf40_r,  f"Δr={dl40_r-rf40_r:+.4f}"),
]:
    yt = y_annot + (0.04 if x2 - x1 > 1 else 0)
    ax_bar.annotate("", xy=(x2, yt), xytext=(x1, yt),
                    arrowprops=dict(arrowstyle="<->", color="gray", lw=1.2))
    ax_bar.text((x1 + x2) / 2, yt + 0.008, label,
                ha="center", va="bottom", fontsize=8.5,
                color="green" if delta > 0 else "red")
ax_bar.set_ylim(max(0, min(vals) - 0.06), y_annot + 0.1)
ax_bar.grid(axis="y", alpha=0.25)
for sp in ["top","right"]: ax_bar.spines[sp].set_visible(False)

# ── Row 1, col 2-3: feature reduction cost ───────────────────────────────────
ax_delta = fig.add_subplot(gs[1, 2:])
delta_vals  = [rf40_r - rf153_r, dl40_r - dl153_r]
delta_labels = ["RF\n153→40", "DL\n153→40"]
delta_colors = ["#1a5276", "#922b21"]
bars2 = ax_delta.bar(delta_labels, delta_vals, color=delta_colors,
                     width=0.45, alpha=0.85)
ax_delta.axhline(0, color="black", linewidth=1)
ax_delta.set_ylabel("Δr  (40 feat − 153 feat)", fontsize=11)
ax_delta.set_title("Cost of 73.9% feature reduction\n(153 → 40 features)", fontsize=12, fontweight="bold")
for bar, val in zip(bars2, delta_vals):
    ax_delta.text(bar.get_x() + bar.get_width()/2,
                  val - 0.003 if val < 0 else val + 0.001,
                  f"{val:+.4f}", ha="center",
                  va="top" if val < 0 else "bottom",
                  fontsize=13, fontweight="bold", color="white" if abs(val)>0.01 else "black")
ax_delta.set_ylim(min(delta_vals) - 0.03, 0.02)
ax_delta.grid(axis="y", alpha=0.25)
for sp in ["top","right"]: ax_delta.spines[sp].set_visible(False)

# ── Row 2: DL training curves ─────────────────────────────────────────────────
for col, (hist, key) in enumerate([(dl153_hist, "DL-153"), (dl40_hist, "DL-40")]):
    ax = fig.add_subplot(gs[2, col*2 : col*2+2])
    ep = range(1, len(hist.history["loss"]) + 1)
    ax.plot(ep, hist.history["loss"],     color=COLOR[key], linewidth=1.8, label="Train loss")
    ax.plot(ep, hist.history["val_loss"], color=COLOR[key], linewidth=1.8,
            linestyle="--", alpha=0.75, label="Val loss")
    ax.set_xlabel("Epoch", fontsize=10); ax.set_ylabel("MSE loss", fontsize=10)
    r_val = dl153_r if key == "DL-153" else dl40_r
    ax.set_title(f"DL training curve — {key.split('-')[1]} features  (r={r_val:.4f})",
                 fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)

plt.suptitle(
    "Architecture comparison: Random Forest vs Deep Learning\n"
    "153 features (full)  vs  40 cluster representatives  |  same train/test split  |  rank-scaled",
    fontsize=15, fontweight="bold",
)
plt.savefig(OUT_DIR / "architecture_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: architecture_comparison/architecture_comparison.png")
