"""
Validate feature importance rankings against actual model performance.

Two experiments:
  1. Learning curve — add features one-by-one in Z_mean4 order, track RF Pearson r
  2. RF built-in importance vs 4-method Z-scores (do they agree?)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler

FEATURES_CSV = PROJECT_ROOT / "example_data/features/features_23410.csv"
SCALER_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
REPS_CSV     = PROJECT_ROOT / "results_analyzer/ablation_output/reduced_pipeline_imputation/imputation_cluster_reps.csv"
ABL_DIR      = PROJECT_ROOT / "results_analyzer/ablation_output"
PRED_DIR     = PROJECT_ROOT / "example_data/predictions"
OUT_DIR      = ABL_DIR / "architecture_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TRUE_SCORE   = "dseq_from_true"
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

# ── Load 4-method scores for 40 reps ─────────────────────────────────────────
reps  = pd.read_csv(REPS_CSV)
zero  = pd.read_csv(ABL_DIR / "ablation_summary.csv").set_index("feature_name")
imp   = pd.read_csv(ABL_DIR / "imputation_ablation_results.csv").set_index("feature_name")
boot  = pd.read_csv(ABL_DIR / "bootstrap_results.csv").set_index("feature_name")
shap_ = pd.read_csv(PRED_DIR / "shap_23410.csv")
shap_["feature_name"] = shap_["feature"].str.replace("_rank$", "", regex=True)
shap_ = shap_.set_index("feature_name")

def zs(s): return (s - s.mean()) / (s.std() + 1e-9)

feat40 = reps["representative"].tolist()
scores = pd.DataFrame({"feature_name": feat40})
scores["z_zero"] = zs(-zero.loc[feat40, "delta"].values)
scores["z_imp"]  = zs(-imp.loc[feat40,  "delta_imputation"].values)
scores["z_boot"] = zs( boot.loc[feat40, "mean_importance"].values)
scores["z_shap"] = zs( shap_.loc[feat40, "mean_shap"].values)
scores["z_mean4"] = (scores["z_zero"] + scores["z_imp"] +
                     scores["z_boot"] + scores["z_shap"]) / 4
scores["agreement"] = reps["agreement"].values
scores["n_members"] = reps["n_members"].values
scores = scores.sort_values("z_mean4", ascending=False).reset_index(drop=True)
scores["rank4"] = range(1, len(scores) + 1)

# ── Same train/test split ─────────────────────────────────────────────────────
idx = np.arange(len(y))
tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)
y_tr, y_te = y[tr_idx], y[te_idx]

def rf_r(feat_list):
    idxs = [feat_names.index(f) for f in feat_list]
    X_tr = X_all[tr_idx][:, idxs]
    X_te = X_all[te_idx][:, idxs]
    rf = RandomForestRegressor(n_estimators=300, max_features=0.5,
                                random_state=SEED, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    y_hat = rf.predict(X_te)
    r, _   = pearsonr(y_te, y_hat)
    rho, _ = spearmanr(y_te, y_hat)
    return r, rho, rf.feature_importances_

# ── Experiment 1: learning curve ──────────────────────────────────────────────
print("\nLearning curve (adding features by Z_mean4 rank)...")
ordered_feats = scores["feature_name"].tolist()   # sorted best→worst

curve_r   = []
curve_rho = []
checkpoints = list(range(1, len(ordered_feats) + 1))
for n in checkpoints:
    r, rho, _ = rf_r(ordered_feats[:n])
    curve_r.append(r)
    curve_rho.append(rho)
    if n in [1, 2, 3, 5, 10, 15, 20, 30, 40]:
        print(f"  top-{n:2d}: Pearson r={r:.4f}  Spearman ρ={rho:.4f}")

# ── Experiment 2: RF built-in importance vs 4-method Z ───────────────────────
print("\nTraining full RF on 40 reps for built-in importance...")
_, _, rf40_imp = rf_r(ordered_feats)

scores["rf_importance"] = rf40_imp[
    [ordered_feats.index(f) for f in ordered_feats]
]
scores["z_rf"] = zs(scores["rf_importance"])

print("\nCorrelation: RF importance vs each method Z-score")
for col, label in [("z_zero","Zero ablation"), ("z_imp","Mean imputation"),
                   ("z_boot","Bootstrap"), ("z_shap","SHAP"), ("z_mean4","Consensus Z_mean4")]:
    r, _   = pearsonr(scores["z_rf"], scores[col])
    rho, _ = spearmanr(scores["z_rf"], scores[col])
    print(f"  RF vs {label:<22}: Pearson r={r:+.3f}  Spearman ρ={rho:+.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(22, 16))

# ── Panel A (top-left wide): learning curve ───────────────────────────────────
ax_lc = fig.add_axes([0.05, 0.62, 0.55, 0.32])

ax_lc.plot(checkpoints, curve_r,   color="#2980b9", linewidth=2.2,
           label="Pearson r", zorder=3)
ax_lc.plot(checkpoints, curve_rho, color="#27ae60", linewidth=2.2,
           linestyle="--", label="Spearman ρ", zorder=3)

# shade contribution zones
ax_lc.axhline(curve_r[-1],  color="#2980b9", linewidth=0.8, linestyle=":", alpha=0.5)
ax_lc.axhline(curve_rho[-1],color="#27ae60", linewidth=0.8, linestyle=":", alpha=0.5)

# annotate key points
for n in [1, 3, 5, 10, 20, 40]:
    ax_lc.axvline(n, color="gray", linewidth=0.6, alpha=0.35)
    ax_lc.text(n + 0.3, curve_r[n-1] + 0.005,
               f"{curve_r[n-1]:.3f}", fontsize=7.5, color="#1a5276")

# color bands for agreement groups
prev = 0
for _, row in scores.iterrows():
    rank = int(row["rank4"])
    c = GROUP_COLOR.get(row["agreement"], "#aaa")
    ax_lc.axvspan(rank - 0.5, rank + 0.5, alpha=0.12, color=c, linewidth=0)

ax_lc.set_xlabel("Number of features added (ranked by Z_mean4: best → worst)", fontsize=11)
ax_lc.set_ylabel("Pearson r / Spearman ρ  (test set)", fontsize=11)
ax_lc.set_title("Learning curve — adding features in 4-method consensus order\n"
                "Coloured bands = agreement group of each added feature",
                fontsize=12, fontweight="bold")
ax_lc.legend(fontsize=10, loc="lower right")
ax_lc.set_xlim(0.5, 40.5)
ax_lc.grid(alpha=0.2)
for sp in ["top","right"]: ax_lc.spines[sp].set_visible(False)

legend_grp = [mpatches.Patch(color=c, alpha=0.4, label=k)
              for k, c in GROUP_COLOR.items() if k != "unknown"]
ax_lc.legend(handles=ax_lc.get_legend_handles_labels()[0] + legend_grp,
             labels =ax_lc.get_legend_handles_labels()[1] +
                     [k for k in GROUP_COLOR if k != "unknown"],
             fontsize=8.5, loc="lower right", ncol=2)

# ── Panel B (top-right): RF importance vs Z_mean4 scatter ────────────────────
ax_sc = fig.add_axes([0.67, 0.62, 0.30, 0.32])
colors_pt = [GROUP_COLOR.get(g, "#888") for g in scores["agreement"]]
sizes_pt  = [120 if g in ("consensus_important","consensus_noisy") else 45
             for g in scores["agreement"]]

ax_sc.scatter(scores["z_mean4"], scores["z_rf"],
              c=colors_pt, s=sizes_pt, alpha=0.82,
              edgecolors="white", linewidth=0.5, zorder=3)

r_rf_z4, _   = pearsonr(scores["z_mean4"], scores["z_rf"])
rho_rf_z4, _ = spearmanr(scores["z_mean4"], scores["z_rf"])
ax_sc.set_xlabel("Z_mean4  (4-method consensus)", fontsize=10)
ax_sc.set_ylabel("RF built-in importance  (Z-score)", fontsize=10)
ax_sc.set_title(f"RF importance vs 4-method consensus\n"
                f"Pearson r={r_rf_z4:+.3f}  Spearman ρ={rho_rf_z4:+.3f}",
                fontsize=11, fontweight="bold")
# label top 5
for _, row in scores.head(5).iterrows():
    ax_sc.annotate(row["feature_name"].replace("_","\n"),
                   (row["z_mean4"], row["z_rf"]),
                   fontsize=6.5, xytext=(4,3), textcoords="offset points",
                   color=GROUP_COLOR.get(row["agreement"],"#555"))
ax_sc.axhline(0, color="gray", linewidth=0.5, alpha=0.4)
ax_sc.axvline(0, color="gray", linewidth=0.5, alpha=0.4)
ax_sc.grid(alpha=0.18)
for sp in ["top","right"]: ax_sc.spines[sp].set_visible(False)

# ── Panel C (bottom-left wide): side-by-side bar Z_mean4 vs RF importance ────
ax_bar = fig.add_axes([0.05, 0.07, 0.88, 0.48])

n = len(scores)
y_pos = np.arange(n)
bh = 0.32

bars1 = ax_bar.barh(y_pos + bh/2, scores["z_mean4"], height=bh,
                    color="#2c3e50", alpha=0.82, label="4-method Z_mean4 (our ranking)")
bars2 = ax_bar.barh(y_pos - bh/2, scores["z_rf"],    height=bh,
                    color="#e67e22", alpha=0.82, label="RF built-in importance (Z-score)")

ax_bar.axvline(0, color="black", linewidth=1)
ax_bar.set_yticks(y_pos)

ylabels = []
for _, row in scores.iterrows():
    nm   = f" [×{int(row['n_members'])}]" if row["n_members"] > 1 else ""
    ylabels.append(f"#{int(row['rank4'])}  {row['feature_name']}{nm}")
ax_bar.set_yticklabels(ylabels, fontsize=7.5)
for i, (_, row) in enumerate(scores.iterrows()):
    ax_bar.get_yticklabels()[i].set_color(
        GROUP_COLOR.get(row["agreement"], "#555"))

ax_bar.set_xlabel("Z-score  (positive = important  |  negative = noisy)", fontsize=11)
ax_bar.set_title(
    "Our 4-method ranking vs RF built-in importance — 40 representatives\n"
    "Colour = agreement group  |  [×N] = cluster size  |  "
    f"Pearson r = {r_rf_z4:+.3f}  Spearman ρ = {rho_rf_z4:+.3f}",
    fontsize=12, fontweight="bold",
)
ax_bar.legend(fontsize=10, loc="lower right")
ax_bar.grid(axis="x", alpha=0.2)
for sp in ["top","right"]: ax_bar.spines[sp].set_visible(False)

plt.suptitle(
    "Do the features we ranked as important actually drive model performance?\n"
    "RF (40 cluster reps, rank-scaled)  |  same train/test split as architecture comparison",
    fontsize=14, fontweight="bold", y=0.98,
)
plt.savefig(OUT_DIR / "feature_importance_validation.png", dpi=155, bbox_inches="tight")
plt.close()
print(f"\nSaved: architecture_comparison/feature_importance_validation.png")
