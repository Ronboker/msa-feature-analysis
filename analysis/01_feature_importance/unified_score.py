"""
Unified feature importance score combining Ablation, SHAP, and Bootstrap.

For each feature we have 3 independent signals:
  - Ablation Z-score  (causal: removal hurts model directly)
  - SHAP Z-score      (correlative: game-theory attribution)
  - Bootstrap Z-score (ensemble: average contribution across random subsets)

Unified score = rank-based consensus (average of percentile ranks).
Why ranks? The three methods are on incommensurable scales and barely
correlate (r=0.39, -0.14, 0.005), so averaging raw Z-scores would be
dominated by whichever method has larger variance. Rank percentiles
put all three on [0,1] and let each vote equally.

Agreement flag:
  "consensus"    — all 3 rank above 50th pct OR all below
  "split"        — 2 agree, 1 disagrees
  "contradiction" — one says top-third, another says bottom-third

Outputs:
  unified_scores.csv      — full table
  unified_ranking.png     — bar chart sorted by unified score
  method_agreement.png    — per-feature agreement heatmap (top 50 + bottom 50)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR      = PROJECT_ROOT / "results_analyzer" / "ablation_output"

# ── Load the three method results ─────────────────────────────────────────────
abl  = pd.read_csv(OUT_DIR / "ablation_summary.csv")
shap = pd.read_csv(OUT_DIR / "comparison_table.csv")       # has shap_rank, mean_shap etc
boot = pd.read_csv(OUT_DIR / "bootstrap_results.csv")
pred = Path(PROJECT_ROOT / "example_data" / "predictions")

# ablation: signal = -delta (positive = important)
abl["abl_signal"] = -abl["delta"]

# SHAP: use mean_shap (signed)
shap_raw = pd.read_csv(pred / "shap_23410.csv")
shap_raw["feature_name"] = shap_raw["feature"].str.replace("_rank$", "", regex=True)
shap_raw = shap_raw.rename(columns={"mean_shap": "shap_signal", "mean_abs_shap": "shap_abs", "rank": "shap_rank"})

# Bootstrap: signal = mean_importance
boot = boot.rename(columns={"mean_importance": "boot_signal",
                             "std_importance":  "boot_std"})

# ── Merge ────────────────────────────────────────────────────────────────────
df = (abl[["feature_name","abl_signal","delta","pearson_r"]]
      .merge(shap_raw[["feature_name","shap_signal","shap_abs","shap_rank"]], on="feature_name")
      .merge(boot[["feature_name","boot_signal","boot_std","ci95_lo","ci95_hi","unstable"]], on="feature_name"))

n = len(df)
print(f"Loaded {n} features")

# ── Z-score each signal ───────────────────────────────────────────────────────
def zscore(s):
    return (s - s.mean()) / (s.std() + 1e-9)

df["z_abl"]  = zscore(df["abl_signal"])
df["z_shap"] = zscore(df["shap_signal"])
df["z_boot"] = zscore(df["boot_signal"])

# ── Percentile rank each signal [0=worst, 1=best] ────────────────────────────
def pct_rank(s):
    return s.rank(pct=True)          # 1.0 = most important

df["pct_abl"]  = pct_rank(df["abl_signal"])
df["pct_shap"] = pct_rank(df["shap_signal"])
df["pct_boot"] = pct_rank(df["boot_signal"])

# ── Unified score = average percentile rank ───────────────────────────────────
df["unified_score"] = (df["pct_abl"] + df["pct_shap"] + df["pct_boot"]) / 3

# ── Agreement flag ────────────────────────────────────────────────────────────
def agreement(row):
    signs = [
        1 if row["pct_abl"]  > 0.5 else -1,
        1 if row["pct_shap"] > 0.5 else -1,
        1 if row["pct_boot"] > 0.5 else -1,
    ]
    if all(s == 1 for s in signs):   return "consensus_important"
    if all(s == -1 for s in signs):  return "consensus_noisy"
    # check strong contradiction: top-third vs bottom-third
    top    = [row["pct_abl"] > 0.667, row["pct_shap"] > 0.667, row["pct_boot"] > 0.667]
    bottom = [row["pct_abl"] < 0.333, row["pct_shap"] < 0.333, row["pct_boot"] < 0.333]
    if any(top) and any(bottom):     return "contradiction"
    return "split"

df["agreement"] = df.apply(agreement, axis=1)

# ── Save full table ───────────────────────────────────────────────────────────
cols_out = [
    "feature_name",
    "abl_signal","z_abl","pct_abl",
    "shap_signal","z_shap","pct_shap",
    "boot_signal","boot_std","z_boot","pct_boot",
    "unified_score","agreement","unstable",
    "ci95_lo","ci95_hi",
]
df_out = df[cols_out].sort_values("unified_score", ascending=False).reset_index(drop=True)
df_out["rank"] = range(1, len(df_out)+1)
df_out.to_csv(OUT_DIR / "unified_scores.csv", index=False)
print("Saved: unified_scores.csv")

# ── Print top/bottom 15 ───────────────────────────────────────────────────────
print("\n── Top 15 features (unified score) ──────────────────────────────────────")
print(f"{'Rank':<5} {'Feature':<50} {'Abl%':>6} {'SHAP%':>6} {'Boot%':>6} {'Unified':>8} {'Agreement'}")
print("─" * 100)
for _, row in df_out.head(15).iterrows():
    print(f"{int(row['rank']):<5} {row['feature_name']:<50} "
          f"{row['pct_abl']:>6.2f} {row['pct_shap']:>6.2f} {row['pct_boot']:>6.2f} "
          f"{row['unified_score']:>8.3f}  {row['agreement']}")

print("\n── Bottom 15 features (most noisy) ──────────────────────────────────────")
for _, row in df_out.tail(15).iloc[::-1].iterrows():
    print(f"{int(row['rank']):<5} {row['feature_name']:<50} "
          f"{row['pct_abl']:>6.2f} {row['pct_shap']:>6.2f} {row['pct_boot']:>6.2f} "
          f"{row['unified_score']:>8.3f}  {row['agreement']}")

print(f"\n── Agreement summary ────────────────────────────────────────────────────")
for k, v in df["agreement"].value_counts().items():
    print(f"  {k:<30}: {v:>3} features")

# ── Plot 1: Unified ranking bar chart (all 153) ───────────────────────────────
df_plot = df_out.sort_values("unified_score", ascending=True).reset_index(drop=True)
y = np.arange(len(df_plot))

AGR_COLORS = {
    "consensus_important": "#27ae60",
    "consensus_noisy":     "#e74c3c",
    "split":               "#f39c12",
    "contradiction":       "#8e44ad",
}

fig, ax = plt.subplots(figsize=(13, len(df_plot) * 0.28 + 3))
bar_colors = [AGR_COLORS[a] for a in df_plot["agreement"]]
ax.barh(y, df_plot["unified_score"] - 0.5, color=bar_colors, alpha=0.85, height=0.7)
ax.axvline(0, color="black", linewidth=0.9)
ax.set_yticks(y)
ax.set_yticklabels(df_plot["feature_name"], fontsize=5.5)
ax.set_xlabel("Unified score − 0.5  (positive = important, negative = noisy)", fontsize=11)
ax.set_title(
    "Unified feature importance — average of Ablation, SHAP, Bootstrap percentile ranks\n"
    "153 features  |  Color = agreement type across 3 methods",
    fontsize=12,
)
legend_handles = [mpatches.Patch(color=c, label=k) for k, c in AGR_COLORS.items()]
ax.legend(handles=legend_handles, loc="lower right", fontsize=9)
ax.grid(axis="x", alpha=0.2)
for sp in ["top","right"]: ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(OUT_DIR / "unified_ranking.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: unified_ranking.png")

# ── Plot 2: Top 30 with per-method breakdown ──────────────────────────────────
top15  = df_out.head(15).copy()
bot15  = df_out.tail(15).copy()
df30   = pd.concat([bot15.iloc[::-1], top15]).reset_index(drop=True)
y30    = np.arange(len(df30))
bar_h  = 0.22

fig2, ax2 = plt.subplots(figsize=(13, len(df30) * 0.55 + 3))

ax2.barh(y30 + bar_h, df30["pct_abl"]  - 0.5, height=bar_h,
         color=["#c0392b" if v >= 0 else "#e67e73" for v in df30["pct_abl"] - 0.5], alpha=0.85)
ax2.barh(y30,          df30["pct_shap"] - 0.5, height=bar_h,
         color=["#2980b9" if v >= 0 else "#7fb3d3" for v in df30["pct_shap"] - 0.5], alpha=0.85)
ax2.barh(y30 - bar_h, df30["pct_boot"] - 0.5, height=bar_h,
         color=["#27ae60" if v >= 0 else "#82c99a" for v in df30["pct_boot"] - 0.5], alpha=0.85)

ax2.axvline(0, color="black", linewidth=0.9)
ax2.axhline(14.5, color="gray", linewidth=1.2, linestyle="--", alpha=0.5)

ax2.set_yticks(y30)
ax2.set_yticklabels(df30["feature_name"], fontsize=9)
ax2.set_xlabel("Percentile rank − 0.5  (positive = above median, negative = below)", fontsize=11)
ax2.set_title(
    "Top 15 important + Top 15 noisy — all 3 methods side by side\n"
    "Each bar shows how each method ranks the feature (above/below median)",
    fontsize=12,
)
legend_handles2 = [
    mpatches.Patch(color="#c0392b", label="Ablation rank"),
    mpatches.Patch(color="#2980b9", label="SHAP rank"),
    mpatches.Patch(color="#27ae60", label="Bootstrap rank"),
    mpatches.Patch(color="#cccccc", label="Light = below median"),
]
ax2.legend(handles=legend_handles2, loc="lower right", fontsize=9)
ax2.grid(axis="x", alpha=0.2)
for sp in ["top","right"]: ax2.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(OUT_DIR / "unified_top30.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: unified_top30.png")

# ── Plot 3: Agreement heatmap (top 30 + bottom 20 by unified score) ───────────
heat_feats = pd.concat([df_out.head(25), df_out.tail(20)]).reset_index(drop=True)
heat_mat   = heat_feats[["pct_abl","pct_shap","pct_boot"]].values

fig3, ax3 = plt.subplots(figsize=(7, len(heat_feats) * 0.38 + 2))
im = ax3.imshow(heat_mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

ax3.set_xticks([0,1,2])
ax3.set_xticklabels(["Ablation\nrank", "SHAP\nrank", "Bootstrap\nrank"], fontsize=10)
ax3.set_yticks(range(len(heat_feats)))
ax3.set_yticklabels(
    [f"#{int(r['rank'])} {r['feature_name']}" for _, r in heat_feats.iterrows()],
    fontsize=7,
)
ax3.set_title(
    "Method agreement heatmap\nTop 25 + Bottom 20 by unified score\n"
    "Green = ranked important  |  Red = ranked noisy",
    fontsize=11,
)

# add separator line between top25 and bottom20
ax3.axhline(24.5, color="white", linewidth=2.5)
ax3.text(1, 24.7, "─── noisy features below ───",
         ha="center", fontsize=8, color="gray", va="bottom")

plt.colorbar(im, ax=ax3, shrink=0.4, label="Percentile rank (1=most important)")
plt.tight_layout()
plt.savefig(OUT_DIR / "method_agreement_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: method_agreement_heatmap.png")
