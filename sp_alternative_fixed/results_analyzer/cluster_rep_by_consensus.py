"""
Compare two representative-selection strategies for the 40 clusters:

  Strategy A (current):  pick by most negative delta_imputation
  Strategy B (new):      pick by highest Z_mean4 (4-method consensus)

Then train RF + DL with each set of 40 reps and compare.
Also runs the learning curve with B's ordering.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
CORR_THRESH  = 0.20   # distance = 1 - |r|, so |r| > 0.80
SEED         = 42
TEST_SIZE    = 0.20

GROUP_COLOR = {
    "consensus_important": "#1a7a4a",
    "consensus_noisy":     "#e74c3c",
    "split":               "#f39c12",
    "contradiction":       "#8e44ad",
    "unknown":             "#7f8c8d",
}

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

# ── Compute Z_mean4 for ALL 153 features ─────────────────────────────────────
print("Computing Z_mean4 for all 153 features...")
zero  = pd.read_csv(ABL_DIR / "ablation_summary.csv").set_index("feature_name")
imp   = pd.read_csv(ABL_DIR / "imputation_ablation_results.csv").set_index("feature_name")
boot  = pd.read_csv(ABL_DIR / "bootstrap_results.csv").set_index("feature_name")
uni   = pd.read_csv(ABL_DIR / "unified_scores.csv").set_index("feature_name")
shap_ = pd.read_csv(PRED_DIR / "shap_23410.csv")
shap_["feature_name"] = shap_["feature"].str.replace("_rank$", "", regex=True)
shap_ = shap_.set_index("feature_name")

def zs(s): return (s - s.mean()) / (s.std() + 1e-9)

all_scores = pd.DataFrame({"feature_name": feat_names})
all_scores["delta_imp"]  = imp.loc[feat_names, "delta_imputation"].values
all_scores["delta_zero"] = zero.loc[feat_names, "delta"].values
all_scores["boot_imp"]   = boot.loc[feat_names, "mean_importance"].values
all_scores["mean_shap"]  = shap_.loc[feat_names, "mean_shap"].values
all_scores["agreement"]  = uni.loc[feat_names, "agreement"].values

all_scores["z_imp"]  = zs(-all_scores["delta_imp"])
all_scores["z_zero"] = zs(-all_scores["delta_zero"])
all_scores["z_boot"] = zs( all_scores["boot_imp"])
all_scores["z_shap"] = zs( all_scores["mean_shap"])
all_scores["z_mean4"] = (all_scores["z_imp"]  + all_scores["z_zero"] +
                          all_scores["z_boot"] + all_scores["z_shap"]) / 4
all_scores = all_scores.set_index("feature_name")

# ── Recompute clusters (same threshold as pipeline) ───────────────────────────
print("Clustering 153 features (|r|>0.80)...")
feat_df = pd.DataFrame(X_all, columns=feat_names)
corr    = feat_df.corr(method="pearson")
dist    = 1 - corr.abs().values
np.fill_diagonal(dist, 0)
dist    = np.clip(dist, 0, None)
dist    = np.nan_to_num(dist, nan=1.0, posinf=1.0, neginf=0.0)
cond    = squareform(dist, checks=False)
cond    = np.clip(cond, 0, None)
Z_link  = linkage(cond, method="average")
labels  = fcluster(Z_link, t=CORR_THRESH, criterion="distance")
n_clust = labels.max()
print(f"  {n_clust} clusters")

all_scores["cluster_id"]   = labels
all_scores["cluster_size"] = all_scores.groupby("cluster_id")["cluster_id"].transform("count")

all_sc_ri = all_scores.reset_index()   # has column "feature_name"

# ── Strategy A: pick by most negative delta_imp (current) ─────────────────────
stratA_feats = (all_sc_ri.sort_values("delta_imp", ascending=True)
                .groupby("cluster_id").first()
                .reset_index()["feature_name"].tolist())

# ── Strategy B: pick by highest Z_mean4 (new) ─────────────────────────────────
stratB_feats = (all_sc_ri.sort_values("z_mean4", ascending=False)
                .groupby("cluster_id").first()
                .reset_index()["feature_name"].tolist())

overlap = set(stratA_feats) & set(stratB_feats)
print(f"\nStrategy A (imputation):  {len(stratA_feats)} reps")
print(f"Strategy B (Z_mean4):     {len(stratB_feats)} reps")
print(f"Overlap (same feature):   {len(overlap)}/{n_clust} clusters")
print(f"Different reps:           {n_clust - len(overlap)} clusters")

for cid in range(1, n_clust + 1):
    fA = (all_sc_ri[all_sc_ri["cluster_id"]==cid]
          .sort_values("delta_imp").iloc[0]["feature_name"])
    fB = (all_sc_ri[all_sc_ri["cluster_id"]==cid]
          .sort_values("z_mean4", ascending=False).iloc[0]["feature_name"])
    if fA != fB:
        sz = (all_sc_ri["cluster_id"]==cid).sum()
        zA  = all_scores.loc[fA, "z_mean4"]
        zB  = all_scores.loc[fB, "z_mean4"]
        print(f"  Cluster {cid:2d} (size={sz}): A={fA:<45} Z={zA:+.2f}  →  "
              f"B={fB:<45} Z={zB:+.2f}")

# ── Train RF with both strategies ─────────────────────────────────────────────
idx = np.arange(len(y))
tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)
y_tr, y_te = y[tr_idx], y[te_idx]

def train_rf(feat_list, label):
    idxs = [feat_names.index(f) for f in feat_list]
    X_tr = X_all[tr_idx][:, idxs]
    X_te = X_all[te_idx][:, idxs]
    rf = RandomForestRegressor(n_estimators=300, max_features=0.5,
                               random_state=SEED, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    y_hat = rf.predict(X_te)
    r, _   = pearsonr(y_te, y_hat)
    rho, _ = spearmanr(y_te, y_hat)
    mae    = np.abs(y_te - y_hat).mean()
    print(f"  RF {label}: r={r:.4f}  Spearman ρ={rho:.4f}  MAE={mae:.4f}")
    return y_hat, r, rho, mae, rf.feature_importances_

print("\n── RF results ──────────────────────────────────────────────────────────")
rA_hat, rA_r, rA_rho, rA_mae, rA_imp = train_rf(stratA_feats, "Strategy A (imputation)")
rB_hat, rB_r, rB_rho, rB_mae, rB_imp = train_rf(stratB_feats, "Strategy B (Z_mean4)  ")

# ── Train DL with both strategies ─────────────────────────────────────────────
def build_dl(n_in):
    inp = tf.keras.Input(shape=(n_in,))
    x = inp
    for units in [64, 128, 64, 512]:
        x = tf.keras.layers.Dense(units)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.PReLU()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(1)(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return m

def train_dl(feat_list, label):
    tf.random.set_seed(SEED); np.random.seed(SEED)
    idxs = [feat_names.index(f) for f in feat_list]
    X_tr = X_all[tr_idx][:, idxs]
    X_te = X_all[te_idx][:, idxs]
    model = build_dl(len(idxs))
    cb = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=25,
                                         restore_best_weights=True, verbose=0),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=10, verbose=0),
    ]
    hist = model.fit(X_tr, y_tr, validation_data=(X_te, y_te),
                     epochs=200, batch_size=64, callbacks=cb, verbose=0)
    y_hat = model.predict(X_te, verbose=0).flatten()
    r, _   = pearsonr(y_te, y_hat)
    rho, _ = spearmanr(y_te, y_hat)
    mae    = np.abs(y_te - y_hat).mean()
    ep     = len(hist.history["loss"])
    print(f"  DL {label}: epochs={ep}  r={r:.4f}  Spearman ρ={rho:.4f}  MAE={mae:.4f}")
    return y_hat, r, rho, mae

print("\n── DL results ──────────────────────────────────────────────────────────")
dA_hat, dA_r, dA_rho, dA_mae = train_dl(stratA_feats, "Strategy A (imputation)")
dB_hat, dB_r, dB_rho, dB_mae = train_dl(stratB_feats, "Strategy B (Z_mean4)  ")

print(f"\n{'='*65}")
print(f"{'':30} {'Pearson r':>10} {'Spearman ρ':>11} {'MAE':>8}")
print(f"{'─'*65}")
print(f"  RF  Strategy A (imputation)  {rA_r:>10.4f} {rA_rho:>11.4f} {rA_mae:>8.4f}")
print(f"  RF  Strategy B (Z_mean4)     {rB_r:>10.4f} {rB_rho:>11.4f} {rB_mae:>8.4f}")
print(f"  RF  Δr (B−A)                 {rB_r-rA_r:>+10.4f}")
print(f"{'─'*65}")
print(f"  DL  Strategy A (imputation)  {dA_r:>10.4f} {dA_rho:>11.4f} {dA_mae:>8.4f}")
print(f"  DL  Strategy B (Z_mean4)     {dB_r:>10.4f} {dB_rho:>11.4f} {dB_mae:>8.4f}")
print(f"  DL  Δr (B−A)                 {dB_r-dA_r:>+10.4f}")
print(f"{'='*65}")

# ── Learning curve for Strategy B ─────────────────────────────────────────────
print("\nLearning curve — Strategy B (Z_mean4 order)...")
scoresB = (all_scores.reset_index()
           .sort_values("z_mean4", ascending=False)
           .groupby("cluster_id").first().reset_index()
           .sort_values("z_mean4", ascending=False).reset_index(drop=True))
scoresB["rank"] = range(1, len(scoresB) + 1)
orderedB = scoresB["feature_name"].tolist()

curve_rA, curve_rB = [], []
curve_rhoA, curve_rhoB = [], []
orderedA_sorted = []
scoresA_df = (all_scores.reset_index()
              .sort_values("delta_imp").groupby("cluster_id").first().reset_index()
              .sort_values("z_mean4", ascending=False).reset_index(drop=True))
orderedA_by_zmean = scoresA_df["feature_name"].tolist()

for n in range(1, n_clust + 1):
    _, r_a, rho_a, _, _ = train_rf(orderedA_by_zmean[:n], f"A top-{n}")
    _, r_b, rho_b, _, _ = train_rf(orderedB[:n],          f"B top-{n}")
    curve_rA.append(r_a); curve_rhoA.append(rho_a)
    curve_rB.append(r_b); curve_rhoB.append(rho_b)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE
# ─────────────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(22, 16))

# ── A: learning curve comparison ─────────────────────────────────────────────
ax = axes[0, 0]
x  = range(1, n_clust + 1)
ax.plot(x, curve_rA, color="#2980b9", linewidth=2.2,
        label="Strategy A — imputation (current)")
ax.plot(x, curve_rB, color="#e74c3c", linewidth=2.2,
        linestyle="--", label="Strategy B — Z_mean4 (4-method)")
ax.fill_between(x, curve_rA, curve_rB,
                where=[b > a for a, b in zip(curve_rA, curve_rB)],
                alpha=0.18, color="#27ae60", label="B > A")
ax.fill_between(x, curve_rA, curve_rB,
                where=[a >= b for a, b in zip(curve_rA, curve_rB)],
                alpha=0.18, color="#e74c3c", label="A ≥ B")
ax.set_xlabel("Number of features (added by Z_mean4 rank)", fontsize=11)
ax.set_ylabel("Pearson r  (test set)", fontsize=11)
ax.set_title("Learning curve: Strategy A vs B\n(same Z_mean4 ordering, different representatives)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10); ax.grid(alpha=0.2)
for sp in ["top","right"]: ax.spines[sp].set_visible(False)

# ── B: bar chart — 4 models ───────────────────────────────────────────────────
ax2 = axes[0, 1]
labels_b = ["RF\nStrat A\n(imputation)", "RF\nStrat B\n(Z_mean4)",
            "DL\nStrat A\n(imputation)", "DL\nStrat B\n(Z_mean4)"]
vals_b   = [rA_r, rB_r, dA_r, dB_r]
cols_b   = ["#1a5276", "#5dade2", "#922b21", "#f1948a"]
bars     = ax2.bar(labels_b, vals_b, color=cols_b, width=0.5, alpha=0.88)
ax2.set_ylim(max(0, min(vals_b) - 0.08), 1.0)
for bar, val in zip(bars, vals_b):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.004,
             f"r={val:.4f}", ha="center", fontsize=11, fontweight="bold")
ax2.axhline(rA_r, color="#1a5276", linewidth=1, linestyle=":", alpha=0.5)
ax2.axhline(dA_r, color="#922b21", linewidth=1, linestyle=":", alpha=0.5)
ax2.set_ylabel("Pearson r (test set)", fontsize=11)
ax2.set_title(f"Strategy A vs B — RF and DL\n"
              f"RF Δr={rB_r-rA_r:+.4f}   DL Δr={dB_r-dA_r:+.4f}",
              fontsize=12, fontweight="bold")
ax2.grid(axis="y", alpha=0.25)
for sp in ["top","right"]: ax2.spines[sp].set_visible(False)

# ── C: scatter true vs predicted — best RF ───────────────────────────────────
best_rf_hat  = rB_hat if rB_r >= rA_r else rA_hat
best_rf_r    = max(rA_r, rB_r)
best_rf_lab  = "B (Z_mean4)" if rB_r >= rA_r else "A (imputation)"
ax3 = axes[1, 0]
ax3.scatter(y_te, best_rf_hat, alpha=0.4, s=18, color="#1a5276", rasterized=True)
mn, mx = float(y_te.min()), float(y_te.max())
ax3.plot([mn,mx],[mn,mx],"k--",linewidth=1,alpha=0.4)
ax3.set_xlabel("True score"); ax3.set_ylabel("Predicted")
ax3.set_title(f"RF best strategy ({best_rf_lab})  r={best_rf_r:.4f}", fontsize=11)
ax3.grid(alpha=0.2)
for sp in ["top","right"]: ax3.spines[sp].set_visible(False)

# ── D: which features changed between strategies ─────────────────────────────
ax4 = axes[1, 1]
changed_clusters = []
for cid in range(1, n_clust + 1):
    grp = all_sc_ri[all_sc_ri["cluster_id"] == cid]
    fA_ = grp.sort_values("delta_imp").iloc[0]
    fB_ = grp.sort_values("z_mean4", ascending=False).iloc[0]
    if fA_["feature_name"] != fB_["feature_name"]:
        changed_clusters.append({
            "cluster": cid,
            "size":    len(grp),
            "feat_A":  fA_["feature_name"],
            "feat_B":  fB_["feature_name"],
            "z_A":     all_scores.loc[fA_["feature_name"], "z_mean4"],
            "z_B":     all_scores.loc[fB_["feature_name"], "z_mean4"],
            "grp_A":   fA_["agreement"],
            "grp_B":   fB_["agreement"],
        })
ch_df = pd.DataFrame(changed_clusters).sort_values("z_B", ascending=False)

y4 = np.arange(len(ch_df))
bh = 0.32
ax4.barh(y4 + bh/2, ch_df["z_A"], height=bh, color="#2980b9", alpha=0.8, label="Strategy A rep Z_mean4")
ax4.barh(y4 - bh/2, ch_df["z_B"], height=bh, color="#e74c3c", alpha=0.8, label="Strategy B rep Z_mean4")
ax4.axvline(0, color="black", linewidth=1)
yticks = [f"cl{int(r['cluster'])} [{int(r['size'])}]  A:{r['feat_A'][:20]}→B:{r['feat_B'][:20]}"
          for _, r in ch_df.iterrows()]
ax4.set_yticks(y4)
ax4.set_yticklabels(yticks, fontsize=7)
ax4.set_xlabel("Z_mean4 of selected representative", fontsize=10)
ax4.set_title(f"Clusters where representative changed ({len(ch_df)} / {n_clust})\n"
              f"Blue=A selection  Red=B selection", fontsize=11, fontweight="bold")
ax4.legend(fontsize=9); ax4.grid(axis="x", alpha=0.2)
for sp in ["top","right"]: ax4.spines[sp].set_visible(False)

plt.suptitle(
    "Representative selection: Strategy A (imputation) vs Strategy B (4-method Z_mean4)\n"
    "Same 40 clusters  |  same train/test split  |  153 clean MSA features",
    fontsize=14, fontweight="bold",
)
plt.tight_layout()
plt.savefig(OUT_DIR / "cluster_rep_by_consensus.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: architecture_comparison/cluster_rep_by_consensus.png")
