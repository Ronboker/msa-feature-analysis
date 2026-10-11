"""
4-method feature importance comparison for the 40 clean cluster representatives.
Methods:
  1. Zero ablation     — zero out the feature column, measure Pearson r drop
  2. Mean imputation   — replace with column mean, measure Pearson r drop
  3. Bootstrap         — random 50% subset sampling, mean(r|in) - mean(r|out)
  4. SHAP              — Shapley game-theory attribution (mean_shap)

All methods Z-score normalised to [same scale] before comparison.
Note: features are the 40 cluster representatives from 153 true MSA features
      (ssp_from_true / rf_from_true / dpos_from_true excluded as data leakage).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ABL_DIR      = PROJECT_ROOT / "results_analyzer" / "ablation_output"
PRED_DIR     = PROJECT_ROOT / "example_data" / "predictions"
OUT_DIR      = ABL_DIR / "presentation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GROUP_COLOR = {
    "consensus_important": "#1a7a4a",
    "consensus_noisy":     "#e74c3c",
    "split":               "#f39c12",
    "contradiction":       "#8e44ad",
    "unknown":             "#7f8c8d",
}
METHOD_COLOR = {
    "Zero ablation":   "#c0392b",
    "Mean imputation": "#2980b9",
    "Bootstrap":       "#27ae60",
    "SHAP":            "#e67e22",
}

# ── Load 40 representatives ───────────────────────────────────────────────────
reps = pd.read_csv(ABL_DIR / "reduced_pipeline_imputation" / "imputation_cluster_reps.csv")
selected = reps["representative"].tolist()
grp_map  = dict(zip(reps["representative"], reps["agreement"]))
n_map    = dict(zip(reps["representative"], reps["n_members"]))

# ── Load all 4 method scores ──────────────────────────────────────────────────
zero = pd.read_csv(ABL_DIR / "ablation_summary.csv")[["feature_name", "delta"]]
zero = zero.rename(columns={"delta": "delta_zero"})

imp  = pd.read_csv(ABL_DIR / "imputation_ablation_results.csv")[["feature_name","delta_imputation"]]

boot = pd.read_csv(ABL_DIR / "bootstrap_results.csv")[["feature_name","mean_importance","std_importance","unstable"]]

shap = pd.read_csv(PRED_DIR / "shap_23410.csv")
shap["feature_name"] = shap["feature"].str.replace("_rank$", "", regex=True)
shap = shap[["feature_name","mean_shap","mean_abs_shap","rank"]].rename(columns={"rank":"shap_rank"})

uni = pd.read_csv(ABL_DIR / "unified_scores.csv")[["feature_name","agreement","unified_score"]]

# ── Build merged table for the 40 reps ───────────────────────────────────────
df = (pd.DataFrame({"feature_name": selected})
      .merge(zero,  on="feature_name", how="left")
      .merge(imp,   on="feature_name", how="left")
      .merge(boot,  on="feature_name", how="left")
      .merge(shap,  on="feature_name", how="left")
      .merge(uni,   on="feature_name", how="left"))

df["n_members"] = df["feature_name"].map(n_map)

# ── Z-score normalise each method ─────────────────────────────────────────────
# Convention: positive Z = feature is important, negative Z = feature is noisy
def zs(s):
    return (s - s.mean()) / (s.std() + 1e-9)

df["z_zero"] = zs(-df["delta_zero"])          # more negative delta → more important
df["z_imp"]  = zs(-df["delta_imputation"])
df["z_boot"] = zs( df["mean_importance"])
df["z_shap"] = zs( df["mean_shap"])
df["z_mean4"] = (df["z_zero"] + df["z_imp"] + df["z_boot"] + df["z_shap"]) / 4

df_sorted = df.sort_values("z_mean4", ascending=False).reset_index(drop=True)
df_sorted["rank4"] = range(1, len(df_sorted) + 1)

# ── Method agreement table ─────────────────────────────────────────────────────
pairs = [("z_zero","z_imp","Zero↔Imputation"),
         ("z_zero","z_boot","Zero↔Bootstrap"),
         ("z_zero","z_shap","Zero↔SHAP"),
         ("z_imp", "z_boot","Imputation↔Bootstrap"),
         ("z_imp", "z_shap","Imputation↔SHAP"),
         ("z_boot","z_shap","Bootstrap↔SHAP")]

print("=" * 65)
print("4-METHOD AGREEMENT (Pearson r on Z-scores, 40 representatives)")
print("=" * 65)
agreements = {}
for a, b, label in pairs:
    r, _  = pearsonr(df[a].fillna(0), df[b].fillna(0))
    rho,_ = spearmanr(df[a].fillna(0), df[b].fillna(0))
    agreements[label] = r
    print(f"  {label:<28} Pearson r = {r:>+.3f}  |  Spearman ρ = {rho:>+.3f}")

print(f"\n{'='*65}")
print("CONSENSUS RANKING (mean of 4 Z-scores)")
print(f"{'='*65}")
print(f"  {'#':<4} {'Feature':<48} {'Z_zero':>7} {'Z_imp':>7} {'Z_boot':>7} {'Z_shap':>7} {'Mean':>7}  {'Group'}")
print("  " + "─"*105)
for _, row in df_sorted.iterrows():
    print(f"  {int(row['rank4']):<4} {row['feature_name']:<48} "
          f"{row['z_zero']:>7.2f} {row['z_imp']:>7.2f} "
          f"{row['z_boot']:>7.2f} {row['z_shap']:>7.2f} "
          f"{row['z_mean4']:>7.2f}  {row['agreement']}")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — 4-method grouped bar chart
# ─────────────────────────────────────────────────────────────────────────────
n    = len(df_sorted)
y    = np.arange(n)
bh   = 0.19

fig, axes = plt.subplots(1, 2, figsize=(22, max(10, n * 0.42 + 4)),
                         gridspec_kw={"width_ratios": [3, 1.4]})

ax = axes[0]
ax.barh(y + 1.5*bh, df_sorted["z_zero"], height=bh,
        color=METHOD_COLOR["Zero ablation"],   alpha=0.85, label="Zero ablation")
ax.barh(y + 0.5*bh, df_sorted["z_imp"],  height=bh,
        color=METHOD_COLOR["Mean imputation"], alpha=0.85, label="Mean imputation")
ax.barh(y - 0.5*bh, df_sorted["z_boot"], height=bh,
        color=METHOD_COLOR["Bootstrap"],       alpha=0.85, label="Bootstrap")
ax.barh(y - 1.5*bh, df_sorted["z_shap"], height=bh,
        color=METHOD_COLOR["SHAP"],            alpha=0.85, label="SHAP")

ax.axvline(0, color="black", linewidth=1)
ax.set_yticks(y)
labels_y = []
for _, row in df_sorted.iterrows():
    nm = f" [×{int(row['n_members'])}]" if row["n_members"] > 1 else ""
    labels_y.append(f"#{int(row['rank4'])}  {row['feature_name']}{nm}")
ax.set_yticklabels(labels_y, fontsize=7.5)

for i, (_, row) in enumerate(df_sorted.iterrows()):
    ax.get_yticklabels()[i].set_color(
        GROUP_COLOR.get(row["agreement"], "#555"))

ax.set_xlabel("Z-score  (positive = important  |  negative = noisy)", fontsize=12)
ax.set_title(
    "4-method feature importance — 40 cluster representatives (153 clean features)\n"
    "[×N] = cluster had N features merged  |  colour = importance group",
    fontsize=13, pad=12,
)
ax.legend(fontsize=10, loc="lower right")
ax.grid(axis="x", alpha=0.2)
for sp in ["top","right"]: ax.spines[sp].set_visible(False)

# ── Right: agreement heatmap 4×4 ─────────────────────────────────────────────
ax2 = axes[1]
methods = ["Zero\nablation", "Mean\nimputation", "Bootstrap", "SHAP"]
zcols   = ["z_zero","z_imp","z_boot","z_shap"]
mat = np.zeros((4,4))
for i, a in enumerate(zcols):
    for j, b in enumerate(zcols):
        r, _ = pearsonr(df[a].fillna(0), df[b].fillna(0))
        mat[i,j] = r

im = ax2.imshow(mat, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
ax2.set_xticks(range(4)); ax2.set_yticks(range(4))
ax2.set_xticklabels(methods, fontsize=10)
ax2.set_yticklabels(methods, fontsize=10)
ax2.xaxis.tick_top(); ax2.xaxis.set_label_position("top")

for i in range(4):
    for j in range(4):
        val = mat[i,j]
        txt = f"{val:.2f}" if i != j else "1.00\n(self)"
        ax2.text(j, i, txt, ha="center", va="center",
                 fontsize=12 if i==j else 14,
                 fontweight="bold", color="black")

plt.colorbar(im, ax=ax2, shrink=0.55, label="Pearson r")
ax2.set_title("Method agreement\n4×4 correlation matrix", fontsize=12, pad=28)

plt.suptitle(
    f"4-Method Comparison: Zero / Imputation / Bootstrap / SHAP\n"
    f"40 cluster representatives  |  153 clean MSA features (no data leakage)",
    fontsize=15, fontweight="bold",
)
plt.tight_layout()
plt.savefig(OUT_DIR / "method_comparison_4way.png", dpi=160, bbox_inches="tight")
plt.close()
print("\nSaved: presentation/method_comparison_4way.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — 6-panel pairwise scatter matrix
# ─────────────────────────────────────────────────────────────────────────────
fig2, axes2 = plt.subplots(2, 3, figsize=(18, 11))
axes2 = axes2.flatten()

for ax_i, (a, b, label) in enumerate(pairs):
    ax  = axes2[ax_i]
    r, _ = pearsonr(df[a].fillna(0), df[b].fillna(0))
    rho,_ = spearmanr(df[a].fillna(0), df[b].fillna(0))
    colors_pt = [GROUP_COLOR.get(grp_map.get(f, "unknown"), "#888")
                 for f in df_sorted["feature_name"]]
    sizes_pt  = [120 if grp_map.get(f) in ("consensus_important","consensus_noisy")
                 else 40 for f in df_sorted["feature_name"]]

    ax.scatter(df[a].fillna(0), df[b].fillna(0),
               c=[GROUP_COLOR.get(grp_map.get(f,"unknown"),"#888") for f in df["feature_name"]],
               s=[120 if grp_map.get(f) in ("consensus_important","consensus_noisy") else 40
                  for f in df["feature_name"]],
               alpha=0.78, edgecolors="white", linewidth=0.5, zorder=3)

    lim = max(df[[a,b]].abs().max()) * 1.2
    ax.plot([-lim,lim],[-lim,lim],"k--",linewidth=0.9,alpha=0.25)
    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.35)
    ax.axvline(0, color="gray", linewidth=0.5, alpha=0.35)

    # label top-3 important consensus features
    top3 = df_sorted[df_sorted["agreement"]=="consensus_important"].head(3)
    for _, row in top3.iterrows():
        ax.annotate(row["feature_name"].replace("_","\n"),
                    (row[a], row[b]), fontsize=6.5,
                    xytext=(4,3), textcoords="offset points",
                    color="#1a7a4a", fontweight="bold")

    name_a = label.split("↔")[0].strip()
    name_b = label.split("↔")[1].strip()
    ax.set_xlabel(f"Z-score  {name_a}", fontsize=10)
    ax.set_ylabel(f"Z-score  {name_b}", fontsize=10)
    ax.set_title(f"{label}\nPearson r = {r:+.3f}  |  Spearman ρ = {rho:+.3f}",
                 fontsize=11)
    ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
    ax.grid(alpha=0.18)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)

legend_handles = [mpatches.Patch(color=c, label=k) for k,c in GROUP_COLOR.items()]
fig2.legend(handles=legend_handles, fontsize=9, loc="lower center",
            ncol=5, bbox_to_anchor=(0.5, -0.02))
plt.suptitle(
    "Pairwise method agreement — all 6 combinations\n"
    "40 cluster representatives  |  large dots = consensus features",
    fontsize=14, fontweight="bold",
)
plt.tight_layout()
plt.savefig(OUT_DIR / "method_pairwise_scatter.png", dpi=160, bbox_inches="tight")
plt.close()
print("Saved: presentation/method_pairwise_scatter.png")
