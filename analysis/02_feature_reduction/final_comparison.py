"""
Final clean comparison:
  - Full model:  153 features
  - Reduced:     41 cluster representatives (Z_mean4 selection)

Both RF and DL, same train/test split.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler

FEATURES_CSV = PROJECT_ROOT / "example_data/features/features_23410.csv"
SCALER_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
ABL_DIR      = PROJECT_ROOT / "results_analyzer/ablation_output"
PRED_DIR     = PROJECT_ROOT / "example_data/predictions"
OUT_DIR      = ABL_DIR / "architecture_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TRUE_SCORE   = "dseq_from_true"
SEED, TEST_SIZE = 42, 0.20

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
print(f"  {len(feat_names)} features | {len(y)} samples")

# ── Build Z_mean4 for all 153 and pick reps ───────────────────────────────────
print("Computing Z_mean4 and clustering...")
def zs(s): return (s - s.mean()) / (s.std() + 1e-9)

zero  = pd.read_csv(ABL_DIR / "ablation_summary.csv").set_index("feature_name")
imp   = pd.read_csv(ABL_DIR / "imputation_ablation_results.csv").set_index("feature_name")
boot  = pd.read_csv(ABL_DIR / "bootstrap_results.csv").set_index("feature_name")
shap_ = pd.read_csv(PRED_DIR / "shap_23410.csv")
shap_["feature_name"] = shap_["feature"].str.replace("_rank$", "", regex=True)
shap_ = shap_.set_index("feature_name")

sc = pd.DataFrame({"feature_name": feat_names})
sc["z_imp"]   = zs(-imp.loc[feat_names,  "delta_imputation"].values)
sc["z_zero"]  = zs(-zero.loc[feat_names, "delta"].values)
sc["z_boot"]  = zs( boot.loc[feat_names, "mean_importance"].values)
sc["z_shap"]  = zs( shap_.loc[feat_names, "mean_shap"].values)
sc["z_mean4"] = (sc["z_imp"] + sc["z_zero"] + sc["z_boot"] + sc["z_shap"]) / 4

feat_df = pd.DataFrame(X_all, columns=feat_names)
corr    = feat_df.corr()
dist    = np.clip(np.nan_to_num(1 - corr.abs().values, nan=1.0), 0, None)
np.fill_diagonal(dist, 0)
labels  = fcluster(linkage(squareform(dist, checks=False), method="average"),
                   t=0.20, criterion="distance")
sc["cluster_id"] = labels

# Z_mean4 representative per cluster
reps41 = (sc.sort_values("z_mean4", ascending=False)
           .groupby("cluster_id").first()
           .reset_index()["feature_name"].tolist())
print(f"  {len(reps41)} cluster representatives selected by Z_mean4")

# ── Split ─────────────────────────────────────────────────────────────────────
idx = np.arange(len(y))
tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)
y_tr, y_te = y[tr_idx], y[te_idx]

keep_idx = [feat_names.index(f) for f in reps41]
X153_tr, X153_te = X_all[tr_idx],              X_all[te_idx]
X41_tr,  X41_te  = X_all[tr_idx][:, keep_idx], X_all[te_idx][:, keep_idx]

# ── RF ────────────────────────────────────────────────────────────────────────
def train_rf(X_tr, X_te, label):
    np.random.seed(SEED)
    rf = RandomForestRegressor(n_estimators=300, max_features=0.5,
                               random_state=SEED, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    yh = rf.predict(X_te)
    r, _ = pearsonr(y_te, yh); rho, _ = spearmanr(y_te, yh)
    mae  = np.abs(y_te - yh).mean()
    print(f"  RF {label}: r={r:.4f}  ρ={rho:.4f}  MAE={mae:.4f}")
    return yh, r, rho, mae

print("\nRF models:")
rf153_yh, rf153_r, rf153_rho, rf153_mae = train_rf(X153_tr, X153_te, "153 features")
rf41_yh,  rf41_r,  rf41_rho,  rf41_mae  = train_rf(X41_tr,  X41_te,  f" {len(reps41)} reps (Z_mean4)")

# ── DL ────────────────────────────────────────────────────────────────────────
def build_dl(n):
    inp = tf.keras.Input(shape=(n,)); x = inp
    for u in [64, 128, 64, 512]:
        x = tf.keras.layers.Dense(u)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.PReLU()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
    m = tf.keras.Model(inp, tf.keras.layers.Dense(1)(x))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return m

def train_dl(X_tr, X_te, label):
    tf.random.set_seed(SEED); np.random.seed(SEED)
    m  = build_dl(X_tr.shape[1])
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=25,
                                            restore_best_weights=True, verbose=0),
          tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                               patience=10, verbose=0)]
    h = m.fit(X_tr, y_tr, validation_data=(X_te, y_te),
              epochs=200, batch_size=64, callbacks=cb, verbose=0)
    yh = m.predict(X_te, verbose=0).flatten()
    r, _ = pearsonr(y_te, yh); rho, _ = spearmanr(y_te, yh)
    mae  = np.abs(y_te - yh).mean()
    print(f"  DL {label}: epochs={len(h.history['loss'])}  r={r:.4f}  ρ={rho:.4f}  MAE={mae:.4f}")
    return yh, r, rho, mae, h

print("\nDL models:")
dl153_yh, dl153_r, dl153_rho, dl153_mae, dl153_h = train_dl(X153_tr, X153_te, "153 features")
dl41_yh,  dl41_r,  dl41_rho,  dl41_mae,  dl41_h  = train_dl(X41_tr,  X41_te,  f" {len(reps41)} reps (Z_mean4)")

# ── Print summary ─────────────────────────────────────────────────────────────
print(f"\n{'='*62}")
print(f"{'MODEL':<30} {'r':>8} {'ρ':>8} {'MAE':>8}")
print(f"{'─'*62}")
print(f"  {'RF  153 features':<28} {rf153_r:>8.4f} {rf153_rho:>8.4f} {rf153_mae:>8.4f}")
print(f"  {'RF  41 reps (Z_mean4)':<28} {rf41_r:>8.4f}  {rf41_rho:>8.4f} {rf41_mae:>8.4f}")
print(f"  {'RF  Δr (41−153)':<28} {rf41_r-rf153_r:>+8.4f}")
print(f"{'─'*62}")
print(f"  {'DL  153 features':<28} {dl153_r:>8.4f} {dl153_rho:>8.4f} {dl153_mae:>8.4f}")
print(f"  {'DL  41 reps (Z_mean4)':<28} {dl41_r:>8.4f} {dl41_rho:>8.4f} {dl41_mae:>8.4f}")
print(f"  {'DL  Δr (41−153)':<28} {dl41_r-dl153_r:>+8.4f}")
print(f"{'='*62}")
print(f"  Feature reduction: 153 → {len(reps41)}  ({100*(1-len(reps41)/153):.1f}% removed)")

# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(20, 12))

COLORS = {"RF-153": "#1a5276", "RF-41": "#5dade2",
          "DL-153": "#922b21", "DL-41": "#f1948a"}

# Scatter true vs predicted — 4 panels
for ax, yh, r_val, label, color in [
    (axes[0,0], rf153_yh, rf153_r, f"RF  153 features  r={rf153_r:.4f}", COLORS["RF-153"]),
    (axes[0,1], rf41_yh,  rf41_r,  f"RF  {len(reps41)} reps (Z_mean4)  r={rf41_r:.4f}",  COLORS["RF-41"]),
    (axes[1,0], dl153_yh, dl153_r, f"DL  153 features  r={dl153_r:.4f}", COLORS["DL-153"]),
    (axes[1,1], dl41_yh,  dl41_r,  f"DL  {len(reps41)} reps (Z_mean4)  r={dl41_r:.4f}",  COLORS["DL-41"]),
]:
    ax.scatter(y_te, yh, alpha=0.35, s=16, color=color, rasterized=True)
    mn, mx = float(y_te.min()), float(y_te.max())
    ax.plot([mn,mx],[mn,mx],"k--",lw=1,alpha=0.4)
    ax.set_xlabel("True score", fontsize=10)
    ax.set_ylabel("Predicted score", fontsize=10)
    ax.set_title(label, fontsize=11, fontweight="bold", color=color)
    ax.grid(alpha=0.2)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)

# Bar chart
ax_b = axes[0,2]
xlabels = [f"RF\n153 feat", f"RF\n{len(reps41)} reps", f"DL\n153 feat", f"DL\n{len(reps41)} reps"]
vals    = [rf153_r, rf41_r, dl153_r, dl41_r]
cols    = [COLORS["RF-153"], COLORS["RF-41"], COLORS["DL-153"], COLORS["DL-41"]]
bars = ax_b.bar(xlabels, vals, color=cols, width=0.5, alpha=0.88)
ax_b.set_ylim(max(0, min(vals)-0.12), 1.0)
for bar, val in zip(bars, vals):
    ax_b.text(bar.get_x()+bar.get_width()/2, val+0.005,
              f"r={val:.4f}", ha="center", fontsize=11, fontweight="bold")
ax_b.axhline(rf153_r, color=COLORS["RF-153"], lw=1, ls=":", alpha=0.5)
ax_b.axhline(dl153_r, color=COLORS["DL-153"], lw=1, ls=":", alpha=0.5)
ax_b.set_ylabel("Pearson r (test set)", fontsize=11)
ax_b.set_title(f"153 features  vs  {len(reps41)} reps (Z_mean4)\n"
               f"RF Δr={rf41_r-rf153_r:+.4f}   DL Δr={dl41_r-dl153_r:+.4f}",
               fontsize=12, fontweight="bold")
ax_b.grid(axis="y", alpha=0.25)
for sp in ["top","right"]: ax_b.spines[sp].set_visible(False)

# DL training curves
ax_dl = axes[1,2]
ep153 = range(1, len(dl153_h.history["loss"])+1)
ep41  = range(1, len(dl41_h.history["loss"])+1)
ax_dl.plot(ep153, dl153_h.history["val_loss"], color=COLORS["DL-153"],
           lw=2, label=f"DL 153 feat  r={dl153_r:.4f}")
ax_dl.plot(ep41,  dl41_h.history["val_loss"],  color=COLORS["DL-41"],
           lw=2, ls="--", label=f"DL {len(reps41)} reps  r={dl41_r:.4f}")
ax_dl.set_xlabel("Epoch"); ax_dl.set_ylabel("Val MSE loss")
ax_dl.set_title("DL validation loss curves", fontsize=11)
ax_dl.legend(fontsize=10); ax_dl.grid(alpha=0.2)
for sp in ["top","right"]: ax_dl.spines[sp].set_visible(False)

plt.suptitle(
    f"153 features  vs  {len(reps41)} cluster representatives (Z_mean4 selection)\n"
    f"73% feature reduction  |  same train/test split  |  RF + DL",
    fontsize=14, fontweight="bold",
)
plt.tight_layout()
out = OUT_DIR / "final_153_vs_41_zmean4.png"
plt.savefig(out, dpi=155, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out.name}")
