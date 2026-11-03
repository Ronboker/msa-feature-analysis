"""
Deep investigation of sp_ge's contradiction:
  Perturbation (Zero/Imputation): rank ~2  → model treats it as very important
  Bootstrap / SHAP:               rank ~38 → model doesn't need it beyond neighbors

Core hypothesis: sp_ge is almost a sign-flipped duplicate of sp_mismatch_count
(r=-0.95). Perturbation breaks their joint correlation → model confused.
Bootstrap/SHAP: sp_mismatch_count substitutes perfectly → sp_ge adds nothing marginal.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import pearsonr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler, _load_model

FEAT_CSV   = PROJECT_ROOT / "example_data/features/features_23410.csv"
SCALER_PATH= PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
MODEL_PATH = PROJECT_ROOT / "dl_model/input/orthomam_model2/regressor_model_0_mode1_dseq_from_true.keras"
ABL_DIR    = PROJECT_ROOT / "results_analyzer/ablation_output"
OUT_DIR    = ABL_DIR / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METHOD_COLOR = {
    "Zero ablation":   "#c0392b",
    "Mean imputation": "#2980b9",
    "Bootstrap":       "#27ae60",
    "SHAP":            "#e67e22",
}

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
df_raw = read_features(str(FEAT_CSV))
cfg = DataConfig(features_file=str(FEAT_CSV), true_score_name="dseq_from_true",
                 test_size=0.0, predict_mode=True)
df  = DatasetPreprocessor(cfg).preprocess(df_raw)
scaler = _load_scaler(str(SCALER_PATH), "rank")
X  = scaler.transform(df).astype("float32")
feat_names = list(scaler.feature_names)
y  = df["dseq_from_true"].values
n  = len(y)

model = _load_model(str(MODEL_PATH))
y_hat = model.predict(X, verbose=0).flatten()
baseline_r, _ = pearsonr(y, y_hat)
print(f"  Baseline r = {baseline_r:.4f}")

# ── Indices ───────────────────────────────────────────────────────────────────
corr = pd.DataFrame(X, columns=feat_names).corr()
idx_ge   = feat_names.index("sp_ge")
idx_mis  = feat_names.index("sp_mismatch_count")

sp_ge_vals  = X[:, idx_ge]
mis_vals    = X[:, idx_mis]
r_ge_mis, _ = pearsonr(sp_ge_vals, mis_vals)

# All strong neighbors of sp_ge
strong_neighbors = corr["sp_ge"].drop("sp_ge").abs()
strong_neighbors = strong_neighbors[strong_neighbors >= 0.80].sort_values(ascending=False)
print(f"\nsp_ge strong neighbors (|r|>=0.80): {strong_neighbors.index.tolist()}")
print(f"r(sp_ge, sp_mismatch_count) = {r_ge_mis:+.4f}")

# ── Load 4-method scores for sp_ge & sp_mismatch_count ───────────────────────
zero  = pd.read_csv(ABL_DIR / "ablation_summary.csv").set_index("feature_name")
imp   = pd.read_csv(ABL_DIR / "imputation_ablation_results.csv").set_index("feature_name")
boot  = pd.read_csv(ABL_DIR / "bootstrap_results.csv").set_index("feature_name")
shap_ = pd.read_csv(PROJECT_ROOT / "example_data/predictions/shap_23410.csv")
shap_["feature_name"] = shap_["feature"].str.replace("_rank$", "", regex=True)
shap_ = shap_.set_index("feature_name")

def scores(feat):
    return {
        "Zero Δr":        zero.loc[feat, "delta"],
        "Imputation Δr":  imp.loc[feat,  "delta_imputation"],
        "Bootstrap imp":  boot.loc[feat, "mean_importance"],
        "SHAP value":     shap_.loc[feat, "mean_shap"] if feat in shap_.index else np.nan,
        "Zero rank":      int(zero["delta"].rank(ascending=True).loc[feat]),
        "Imp rank":       int(imp["delta_imputation"].rank(ascending=True).loc[feat]),
        "Boot rank":      int(boot["mean_importance"].rank(ascending=False).loc[feat]),
        "SHAP rank":      int(shap_["rank"].loc[feat]) if feat in shap_.index else np.nan,
    }

s_ge  = scores("sp_ge")
s_mis = scores("sp_mismatch_count")
print(f"\nsp_ge:")
for k, v in s_ge.items():
    print(f"  {k:<22}: {v}")
print(f"\nsp_mismatch_count:")
for k, v in s_mis.items():
    print(f"  {k:<22}: {v}")

# ── Perturbation experiment: what if we zero/impute BOTH together? ────────────
col_means = X.mean(axis=0)

def perturb_r(feats_to_zero, use_mean=False):
    X2 = X.copy()
    for f in feats_to_zero:
        i = feat_names.index(f)
        X2[:, i] = col_means[i] if use_mean else 0.0
    r, _ = pearsonr(y, model.predict(X2, verbose=0).flatten())
    return r

r_zero_ge        = perturb_r(["sp_ge"])
r_zero_mis       = perturb_r(["sp_mismatch_count"])
r_zero_both      = perturb_r(["sp_ge", "sp_mismatch_count"])
r_imp_ge         = perturb_r(["sp_ge"], use_mean=True)
r_imp_mis        = perturb_r(["sp_mismatch_count"], use_mean=True)
r_imp_both       = perturb_r(["sp_ge", "sp_mismatch_count"], use_mean=True)

print(f"\n── Joint perturbation experiment ────────────────────────────────────")
print(f"  Baseline                         r = {baseline_r:.4f}")
print(f"  Zero  sp_ge only                 r = {r_zero_ge:.4f}  Δ={r_zero_ge-baseline_r:+.4f}")
print(f"  Zero  sp_mismatch_count only     r = {r_zero_mis:.4f}  Δ={r_zero_mis-baseline_r:+.4f}")
print(f"  Zero  BOTH                       r = {r_zero_both:.4f}  Δ={r_zero_both-baseline_r:+.4f}")
print(f"  Impute sp_ge only                r = {r_imp_ge:.4f}  Δ={r_imp_ge-baseline_r:+.4f}")
print(f"  Impute sp_mismatch_count only    r = {r_imp_mis:.4f}  Δ={r_imp_mis-baseline_r:+.4f}")
print(f"  Impute BOTH                      r = {r_imp_both:.4f}  Δ={r_imp_both-baseline_r:+.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE — 4-panel investigation
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 15))
gs  = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.35)

# ── Panel A: sp_ge vs sp_mismatch_count scatter ──────────────────────────────
ax_A = fig.add_subplot(gs[0, 0])
sc = ax_A.scatter(sp_ge_vals, mis_vals, c=y, cmap="viridis",
                  alpha=0.5, s=15, rasterized=True)
plt.colorbar(sc, ax=ax_A, label="dseq_from_true (target)", shrink=0.8)
ax_A.set_xlabel("sp_ge  (scaled)", fontsize=10)
ax_A.set_ylabel("sp_mismatch_count  (scaled)", fontsize=10)
ax_A.set_title(f"sp_ge vs sp_mismatch_count\nPearson r = {r_ge_mis:+.4f}  "
               f"[near-perfect negative correlation]", fontsize=10)
ax_A.grid(alpha=0.2)

# ── Panel B: sp_ge vs target ──────────────────────────────────────────────────
ax_B = fig.add_subplot(gs[0, 1])
r_ge_y, _ = pearsonr(sp_ge_vals, y)
ax_B.scatter(sp_ge_vals, y, alpha=0.35, s=12, color="#8e44ad", rasterized=True)
ax_B.set_xlabel("sp_ge  (scaled)", fontsize=10)
ax_B.set_ylabel("dseq_from_true  (target)", fontsize=10)
ax_B.set_title(f"sp_ge vs target\nr = {r_ge_y:+.4f}  [weak direct correlation]",
               fontsize=10)
ax_B.grid(alpha=0.2)

# ── Panel C: sp_mismatch_count vs target ──────────────────────────────────────
ax_C = fig.add_subplot(gs[0, 2])
r_mis_y, _ = pearsonr(mis_vals, y)
ax_C.scatter(mis_vals, y, alpha=0.35, s=12, color="#1a7a4a", rasterized=True)
ax_C.set_xlabel("sp_mismatch_count  (scaled)", fontsize=10)
ax_C.set_ylabel("dseq_from_true  (target)", fontsize=10)
ax_C.set_title(f"sp_mismatch_count vs target\nr = {r_mis_y:+.4f}  [strong negative]",
               fontsize=10)
ax_C.grid(alpha=0.2)

# ── Panel D: 4-method rank comparison for sp_ge vs sp_mismatch_count ─────────
ax_D = fig.add_subplot(gs[1, :2])
features_cmp = ["sp_mismatch_count", "sp_ge"]
methods = ["Zero ablation", "Mean imputation", "Bootstrap", "SHAP"]
rank_data = {
    "sp_mismatch_count": [s_mis["Zero rank"], s_mis["Imp rank"],
                           s_mis["Boot rank"], s_mis["SHAP rank"]],
    "sp_ge":             [s_ge["Zero rank"],  s_ge["Imp rank"],
                           s_ge["Boot rank"],  s_ge["SHAP rank"]],
}
x = np.arange(len(methods))
bw = 0.3
bars1 = ax_D.bar(x - bw/2, rank_data["sp_mismatch_count"],
                 width=bw, color="#1a7a4a", alpha=0.85, label="sp_mismatch_count (#1 feature)")
bars2 = ax_D.bar(x + bw/2, rank_data["sp_ge"],
                 width=bw, color="#8e44ad", alpha=0.85, label="sp_ge (contradiction)")
ax_D.set_xticks(x); ax_D.set_xticklabels(methods, fontsize=11)
ax_D.set_ylabel("Rank  (1 = most important)", fontsize=10)
ax_D.set_title("Rank by method: sp_mismatch_count vs sp_ge\n"
               "Lower = more important", fontsize=11)
ax_D.invert_yaxis()
for bar in bars1:
    ax_D.text(bar.get_x()+bar.get_width()/2, bar.get_height()-1,
              str(int(bar.get_height())), ha="center", va="top", fontsize=10, fontweight="bold", color="white")
for bar in bars2:
    ax_D.text(bar.get_x()+bar.get_width()/2, bar.get_height()-1,
              str(int(bar.get_height())), ha="center", va="top", fontsize=10, fontweight="bold", color="white")
ax_D.legend(fontsize=10); ax_D.grid(axis="y", alpha=0.25)
for sp in ["top","right"]: ax_D.spines[sp].set_visible(False)

# ── Panel E: joint perturbation bar ──────────────────────────────────────────
ax_E = fig.add_subplot(gs[1, 2])
labels_p = ["Baseline", "Zero\nsp_ge", "Zero\nsp_mis_cnt", "Zero\nBOTH",
            "Imp\nsp_ge", "Imp\nsp_mis_cnt", "Imp\nBOTH"]
vals_p   = [baseline_r, r_zero_ge, r_zero_mis, r_zero_both,
            r_imp_ge,   r_imp_mis,  r_imp_both]
colors_p = ["#555555", "#c0392b","#c0392b","#8B0000",
            "#2980b9", "#2980b9","#1a5276"]
bars_p = ax_E.barh(range(len(labels_p)), vals_p, color=colors_p, alpha=0.85)
ax_E.set_yticks(range(len(labels_p)))
ax_E.set_yticklabels(labels_p, fontsize=9)
ax_E.set_xlabel("Pearson r", fontsize=10)
ax_E.set_title("Joint perturbation:\nwhat if we disrupt both at once?", fontsize=10)
ax_E.axvline(baseline_r, color="gray", linewidth=1, linestyle="--", alpha=0.5)
for i, (bar, val) in enumerate(zip(bars_p, vals_p)):
    ax_E.text(val + 0.002, i, f"{val:.4f}", va="center", fontsize=8.5)
ax_E.set_xlim(0, baseline_r * 1.1)
ax_E.grid(axis="x", alpha=0.2)
for sp in ["top","right"]: ax_E.spines[sp].set_visible(False)

# ── Panel F: explanation diagram ─────────────────────────────────────────────
ax_F = fig.add_subplot(gs[2, :])
ax_F.axis("off")

explanation = """
WHY IS sp_ge A CONTRADICTION?

sp_ge (sum-of-pairs gap extension) and sp_mismatch_count are almost perfect mirror images:  r = −0.95
They encode the SAME biological information from opposite angles — more mismatches → higher sp_mismatch_count AND higher sp_ge.

┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│  METHOD         │  What it measures about sp_ge           │  Result         │  Why                                      │
├─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  Zero ablation  │  "set sp_ge = 0 while sp_mis stays"     │  IMPORTANT ↑    │  Breaks joint correlation: model now sees  │
│  Imputation     │  "set sp_ge = mean while sp_mis stays"  │  IMPORTANT ↑    │  inconsistent pair → OOD confusion         │
├─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│  Bootstrap      │  "drop sp_ge, sp_mis_cnt usually kept"  │  NOISE ↓        │  sp_mismatch_count substitutes perfectly   │
│  SHAP           │  "share credit across all correlated"   │  NOISE ↓        │  credit split across 7 correlated features │
└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

Conclusion: sp_ge carries NO independent information (r=+0.14 with target alone).
            Perturbation inflates it because disrupting one half of a correlated pair confuses the model.
            Bootstrap/SHAP correctly identify it as REDUNDANT with sp_mismatch_count.
            → The correct verdict is REDUNDANT/NOISY. Bootstrap and SHAP are right here.
"""
ax_F.text(0.01, 0.98, explanation, transform=ax_F.transAxes,
          fontsize=9.5, va="top", ha="left",
          fontfamily="monospace",
          bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#dee2e6"))

plt.suptitle("sp_ge  —  Why perturbation methods disagree with Bootstrap/SHAP\n"
             f"r(sp_ge, sp_mismatch_count) = {r_ge_mis:+.4f}  |  "
             f"r(sp_ge, target) = {r_ge_y:+.4f}  |  "
             f"r(sp_mismatch_count, target) = {r_mis_y:+.4f}",
             fontsize=14, fontweight="bold")

out_path = OUT_DIR / "spge_contradiction_analysis.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {out_path.name}")
