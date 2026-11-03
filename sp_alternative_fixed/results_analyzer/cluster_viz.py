"""
Visualise the 41 feature clusters:
  Panel A — dendrogram (cut line at |r|=0.80)
  Panel B — cluster size bar chart, coloured by representative's group
  Panel C — heatmap of representative × representative correlation
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import BoundaryNorm
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler

FEATURES_CSV = PROJECT_ROOT / "example_data/features/features_23410.csv"
SCALER_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
ABL_DIR      = PROJECT_ROOT / "results_analyzer/ablation_output"
OUT_DIR      = ABL_DIR / "architecture_comparison"

GROUP_COLOR = {
    "consensus_important": "#1a7a4a",
    "consensus_noisy":     "#e74c3c",
    "split":               "#f39c12",
    "contradiction":       "#8e44ad",
    "unknown":             "#7f8c8d",
}

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading...")
df_raw = read_features(str(FEATURES_CSV))
cfg    = DataConfig(features_file=str(FEATURES_CSV), true_score_name="dseq_from_true",
                    test_size=0.0, predict_mode=True)
df     = DatasetPreprocessor(cfg).preprocess(df_raw)
scaler = _load_scaler(str(SCALER_PATH), "rank")
X      = scaler.transform(df).astype("float32")
feat_names = list(scaler.feature_names)

corr = pd.DataFrame(X, columns=feat_names).corr()
dist = np.clip(np.nan_to_num(1 - corr.abs().values, nan=1.0), 0, None)
np.fill_diagonal(dist, 0)
Z_link = linkage(squareform(dist, checks=False), method="average")
labels = fcluster(Z_link, t=0.20, criterion="distance")

# Load cluster assignments
cl = pd.read_csv(ABL_DIR / "cluster_assignments_full.csv")
reps = cl[cl["is_rep"]].copy().sort_values("cluster_id")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — Dendrogram
# ─────────────────────────────────────────────────────────────────────────────
print("Drawing dendrogram...")
fig1, ax = plt.subplots(figsize=(22, 10))

leaf_colors = []
for fn in feat_names:
    row = cl[cl["feature_name"] == fn]
    grp = row["agreement"].values[0] if len(row) else "unknown"
    leaf_colors.append(GROUP_COLOR.get(grp, "#888"))

ddata = dendrogram(
    Z_link,
    labels=feat_names,
    leaf_rotation=90,
    leaf_font_size=4.5,
    color_threshold=0.20,
    above_threshold_color="#bbbbbb",
    ax=ax,
    no_plot=False,
)
ax.axhline(0.20, color="red", linewidth=1.5, linestyle="--",
           label="Cut threshold  |r| = 0.80  (distance = 0.20)")

# colour leaf labels by agreement group
for lbl in ax.get_xticklabels():
    fname = lbl.get_text()
    row   = cl[cl["feature_name"] == fname]
    grp   = row["agreement"].values[0] if len(row) else "unknown"
    lbl.set_color(GROUP_COLOR.get(grp, "#888"))
    is_rep = row["is_rep"].values[0] if len(row) else False
    if is_rep:
        lbl.set_fontweight("bold")
        lbl.set_fontsize(5.5)

legend_handles = [mpatches.Patch(color=c, label=k) for k, c in GROUP_COLOR.items()]
legend_handles.append(plt.Line2D([0],[0], color="red", lw=1.5, ls="--",
                                  label="Cut: |r|=0.80"))
ax.legend(handles=legend_handles, fontsize=9, loc="upper right")
ax.set_xlabel("Features  (bold = cluster representative)", fontsize=11)
ax.set_ylabel("Distance  (1 − |Pearson r|)", fontsize=11)
ax.set_title(
    f"Hierarchical clustering dendrogram — 153 MSA features → {labels.max()} clusters\n"
    f"Cut at distance=0.20 (|r|>0.80)  |  leaf colour = agreement group  |  bold = representative",
    fontsize=13, fontweight="bold",
)
plt.tight_layout()
plt.savefig(OUT_DIR / "cluster_dendrogram.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: cluster_dendrogram.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — Cluster summary bar chart
# ─────────────────────────────────────────────────────────────────────────────
print("Drawing cluster summary...")
cl_sizes = (cl.groupby("cluster_id")
             .agg(size=("feature_name","count"))
             .reset_index()
             .merge(reps[["cluster_id","representative","agreement","z_mean4"]], on="cluster_id")
             .sort_values("size", ascending=False))

fig2, axes2 = plt.subplots(1, 2, figsize=(24, 12),
                            gridspec_kw={"width_ratios": [2, 1]})

# Left: horizontal bar per cluster, sorted by size
ax2 = axes2[0]
y   = np.arange(len(cl_sizes))
colors_bar = [GROUP_COLOR.get(g, "#888") for g in cl_sizes["agreement"]]
bars = ax2.barh(y, cl_sizes["size"], color=colors_bar, alpha=0.85, height=0.7)

for i, (_, row) in enumerate(cl_sizes.iterrows()):
    size = int(row["size"])
    ax2.text(size + 0.2, i,
             f"  [{size}]  {row['representative']}   Z={row['z_mean4']:+.2f}",
             va="center", fontsize=7.5,
             color=GROUP_COLOR.get(row["agreement"], "#555"),
             fontweight="bold" if size > 5 else "normal")

ax2.set_yticks(y)
ax2.set_yticklabels([f"Cluster {int(r['cluster_id'])}" for _, r in cl_sizes.iterrows()],
                    fontsize=8)
ax2.set_xlabel("Number of features in cluster", fontsize=11)
ax2.set_title(
    f"41 clusters sorted by size\n"
    f"Label = representative + Z_mean4  |  colour = representative's agreement group",
    fontsize=12, fontweight="bold",
)
ax2.set_xlim(0, cl_sizes["size"].max() + 18)
ax2.grid(axis="x", alpha=0.2)
for sp in ["top", "right"]: ax2.spines[sp].set_visible(False)

legend_h = [mpatches.Patch(color=c, label=k) for k, c in GROUP_COLOR.items()]
ax2.legend(handles=legend_h, fontsize=9, loc="lower right")

# Right: pie chart of cluster size distribution
ax3 = axes2[1]
size_bins  = [1, 2, 3, 5, 10, 100]
bin_labels = ["singleton\n(1)", "2", "3–4", "5–9", "10+"]
bin_counts = []
for lo, hi in zip(size_bins, size_bins[1:]):
    if hi == 100:
        cnt = (cl_sizes["size"] >= lo).sum()
    else:
        cnt = ((cl_sizes["size"] >= lo) & (cl_sizes["size"] < hi)).sum()
    bin_counts.append(cnt)

pie_colors = ["#aed6f1","#85c1e9","#5dade2","#2e86c1","#1a5276"]
wedges, texts, autotexts = ax3.pie(
    bin_counts, labels=bin_labels, colors=pie_colors,
    autopct=lambda p: f"{p:.0f}%\n({int(round(p*len(cl_sizes)/100))})",
    startangle=140, pctdistance=0.75,
    textprops={"fontsize": 10},
)
for at in autotexts:
    at.set_fontsize(9)
ax3.set_title("Cluster size distribution\n(41 clusters total)", fontsize=12, fontweight="bold")

# Add cluster 25 annotation
ax3.text(0, -1.45,
         "Cluster 25: 72 features\n(all sp-scoring variants)",
         ha="center", fontsize=9, style="italic", color="#1a5276")

plt.suptitle(
    "Feature clustering: 153 MSA features → 41 clusters  (|r| > 0.80)\n"
    "Each cluster's representative is the feature with highest Z_mean4 (4-method consensus)",
    fontsize=14, fontweight="bold",
)
plt.tight_layout()
plt.savefig(OUT_DIR / "cluster_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: cluster_summary.png")

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — heatmap of 41 reps × 41 reps correlation
# ─────────────────────────────────────────────────────────────────────────────
print("Drawing representative heatmap...")
rep_list = reps.sort_values("z_mean4", ascending=False)["representative"].tolist()
rep_corr = corr.loc[rep_list, rep_list]

rep_labels = []
for f in rep_list:
    row = reps[reps["representative"] == f].iloc[0]
    nm = f if len(f) <= 28 else f[:26] + ".."
    rep_labels.append(nm)

fig3, ax4 = plt.subplots(figsize=(18, 16))
mask = np.eye(len(rep_list), dtype=bool)
sns.heatmap(
    rep_corr, annot=False, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    ax=ax4, mask=mask,
    xticklabels=rep_labels, yticklabels=rep_labels,
    linewidths=0.3, linecolor="#eee",
    cbar_kws={"shrink": 0.6, "label": "Pearson r"},
)
ax4.set_xticklabels(ax4.get_xticklabels(), fontsize=7, rotation=45, ha="right")
for i, lbl in enumerate(ax4.get_yticklabels()):
    fname = rep_list[i]
    row   = reps[reps["representative"] == fname]
    grp   = row["agreement"].values[0] if len(row) else "unknown"
    lbl.set_color(GROUP_COLOR.get(grp, "#555"))
    lbl.set_fontsize(7.5)
for i, lbl in enumerate(ax4.get_xticklabels()):
    fname = rep_list[i]
    row   = reps[reps["representative"] == fname]
    grp   = row["agreement"].values[0] if len(row) else "unknown"
    lbl.set_color(GROUP_COLOR.get(grp, "#555"))

ax4.set_title(
    "41 cluster representatives × correlation matrix\n"
    "Sorted by Z_mean4 (best→worst)  |  row/col colour = agreement group\n"
    "By construction |r| < 0.80 between any two representatives",
    fontsize=12, fontweight="bold", pad=16,
)
legend_h2 = [mpatches.Patch(color=c, label=k) for k, c in GROUP_COLOR.items()]
ax4.legend(handles=legend_h2, fontsize=8, loc="upper right",
           bbox_to_anchor=(1.18, 1))
plt.tight_layout()
plt.savefig(OUT_DIR / "cluster_rep_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: cluster_rep_heatmap.png")
