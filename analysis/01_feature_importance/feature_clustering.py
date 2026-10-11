"""
Feature clustering based on correlation matrix.

Distance = 1 - |r|  (so r=1 or r=-1 → distance=0, r=0 → distance=1)
Hierarchical clustering with average linkage.

Outputs:
  cluster_dendrogram.png  — dendrogram with cluster coloring
  cluster_heatmap.png     — reordered correlation heatmap
  cluster_assignments.csv — feature → cluster mapping
  cluster_summary.txt     — human-readable cluster descriptions
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler

FEATURES_CSV = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
SCALER_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
OUT_DIR      = PROJECT_ROOT / "results_analyzer" / "ablation_output"
TRUE_SCORE   = "dseq_from_true"

DISTANCE_THRESHOLD = 0.30   # |r| > 0.70 → same cluster


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load & scale ─────────────────────────────────────────────────────────
    print("Loading features...")
    df_raw   = read_features(str(FEATURES_CSV))
    data_cfg = DataConfig(features_file=str(FEATURES_CSV),
                          true_score_name=TRUE_SCORE,
                          test_size=0.0, predict_mode=True)
    df       = DatasetPreprocessor(data_cfg).preprocess(df_raw)
    scaler   = _load_scaler(str(SCALER_PATH), "rank")
    X_scaled = scaler.transform(df)
    feat_names = list(scaler.feature_names)
    feat_df    = pd.DataFrame(X_scaled, columns=feat_names)

    # ── Correlation → distance matrix ────────────────────────────────────────
    print("Computing correlation matrix...")
    corr = feat_df.corr(method="pearson")
    dist = 1 - corr.abs()
    np.fill_diagonal(dist.values, 0.0)
    dist_arr = dist.values.copy()
    dist_arr = np.nan_to_num(dist_arr, nan=1.0, posinf=1.0, neginf=0.0)
    np.clip(dist_arr, 0.0, 1.0, out=dist_arr)
    np.fill_diagonal(dist_arr, 0.0)
    dist_condensed = squareform(dist_arr, checks=False)

    # ── Hierarchical clustering ───────────────────────────────────────────────
    print("Clustering...")
    Z = linkage(dist_condensed, method="average")
    labels = fcluster(Z, t=DISTANCE_THRESHOLD, criterion="distance")
    n_clusters = labels.max()
    print(f"Found {n_clusters} clusters at distance threshold {DISTANCE_THRESHOLD} (|r| > {1-DISTANCE_THRESHOLD:.2f})")

    # ── Load Z-score + contradiction data ────────────────────────────────────
    try:
        zdf  = pd.read_csv(OUT_DIR / "impact_zscore.csv")
        cdf  = pd.read_csv(OUT_DIR / "contradiction_analysis.csv")
        meta = pd.merge(zdf[["feature_name","z_combined","z_ablation","z_shap"]],
                        cdf[["feature_name","quadrant"]], on="feature_name", how="left")
    except Exception:
        meta = pd.DataFrame({"feature_name": feat_names})

    # ── Cluster assignments ───────────────────────────────────────────────────
    assign = pd.DataFrame({"feature_name": feat_names, "cluster": labels})
    assign = assign.merge(meta, on="feature_name", how="left")
    assign = assign.sort_values(["cluster", "z_combined"], ascending=[True, False])
    assign.to_csv(OUT_DIR / "cluster_assignments.csv", index=False)

    # ── Cluster summary ───────────────────────────────────────────────────────
    lines = []
    lines.append(f"FEATURE CLUSTERS — threshold |r| > {1-DISTANCE_THRESHOLD:.2f}\n")
    lines.append(f"Total clusters: {n_clusters}  |  Total features: {len(feat_names)}\n")
    lines.append("="*70 + "\n")

    cluster_sizes = assign.groupby("cluster").size().sort_values(ascending=False)
    for cid in cluster_sizes.index:
        sub = assign[assign["cluster"] == cid].copy()
        size = len(sub)
        # dominant quadrant
        if "quadrant" in sub.columns:
            quad_counts = sub["quadrant"].value_counts()
            dom_quad = quad_counts.index[0] if len(quad_counts) else "?"
        else:
            dom_quad = "?"
        # best feature by z_combined
        if "z_combined" in sub.columns and sub["z_combined"].notna().any():
            best = sub.loc[sub["z_combined"].idxmax(), "feature_name"]
            best_z = sub["z_combined"].max()
        else:
            best, best_z = sub.iloc[0]["feature_name"], float("nan")

        lines.append(f"Cluster {cid:>2}  ({size:>3} features)  best: {best} (z={best_z:.2f})\n")
        lines.append(f"  Dominant quadrant: {dom_quad}\n")
        for _, row in sub.iterrows():
            z = f"{row['z_combined']:.2f}" if "z_combined" in row and pd.notna(row["z_combined"]) else "   ?"
            q = row.get("quadrant", "?") or "?"
            q_short = q[:2] if q else "?"
            lines.append(f"    [{q_short}] z={z:>6}  {row['feature_name']}\n")
        lines.append("\n")

    summary_path = OUT_DIR / "cluster_summary.txt"
    summary_path.write_text("".join(lines))
    print(f"Saved: cluster_summary.txt")

    # ── Plot 1: Dendrogram ────────────────────────────────────────────────────
    PALETTE = plt.cm.tab20.colors
    cluster_colors = {i: PALETTE[(i-1) % len(PALETTE)] for i in range(1, n_clusters+1)}
    feat_cluster   = dict(zip(feat_names, labels))

    fig, ax = plt.subplots(figsize=(22, 10))
    ddata = dendrogram(
        Z,
        labels=feat_names,
        leaf_rotation=90,
        leaf_font_size=5,
        color_threshold=DISTANCE_THRESHOLD,
        ax=ax,
    )
    ax.axhline(DISTANCE_THRESHOLD, color="red", linestyle="--", linewidth=1.2,
               label=f"Cut threshold (|r|>{1-DISTANCE_THRESHOLD:.2f})")
    ax.set_title(
        f"Feature Hierarchical Clustering  ({n_clusters} clusters)\n"
        f"Distance = 1 − |Pearson r|  |  Cut at d={DISTANCE_THRESHOLD} (|r|>{1-DISTANCE_THRESHOLD:.2f})",
        fontsize=13,
    )
    ax.set_ylabel("Distance (1 − |r|)", fontsize=11)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cluster_dendrogram.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: cluster_dendrogram.png")

    # ── Plot 2: Reordered heatmap ─────────────────────────────────────────────
    order = [feat_names[i] for i in ddata["leaves"]]
    corr_ordered = corr.loc[order, order]

    # cluster boundary lines
    leaf_clusters = [feat_cluster[f] for f in order]
    boundaries = []
    for i in range(1, len(leaf_clusters)):
        if leaf_clusters[i] != leaf_clusters[i-1]:
            boundaries.append(i)

    fig2, ax2 = plt.subplots(figsize=(20, 18))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(
        corr_ordered,
        ax=ax2,
        cmap=cmap,
        center=0, vmin=-1, vmax=1,
        xticklabels=True, yticklabels=True,
        linewidths=0,
        cbar_kws={"shrink": 0.5, "label": "Pearson r"},
    )
    for b in boundaries:
        ax2.axhline(b, color="white", linewidth=1.5)
        ax2.axvline(b, color="white", linewidth=1.5)

    ax2.set_xticklabels(ax2.get_xticklabels(), fontsize=4, rotation=90)
    ax2.set_yticklabels(ax2.get_yticklabels(), fontsize=4, rotation=0)
    ax2.set_title(
        f"Correlation heatmap — reordered by clustering  ({n_clusters} clusters)\n"
        "White lines = cluster boundaries",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cluster_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: cluster_heatmap.png")

    # ── Plot 3: Cluster size + quality bar chart ──────────────────────────────
    cluster_info = assign.groupby("cluster").agg(
        size=("feature_name", "count"),
        best_z=("z_combined", "max"),
        mean_z=("z_combined", "mean"),
    ).reset_index().sort_values("best_z", ascending=True)

    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(14, max(6, n_clusters * 0.4 + 2)))
    y = np.arange(len(cluster_info))

    ax3a.barh(y, cluster_info["size"],
              color=[PALETTE[(c-1) % len(PALETTE)] for c in cluster_info["cluster"]],
              alpha=0.85)
    ax3a.set_yticks(y)
    ax3a.set_yticklabels([f"Cluster {c}" for c in cluster_info["cluster"]], fontsize=8)
    ax3a.set_xlabel("Number of features", fontsize=10)
    ax3a.set_title("Cluster sizes", fontsize=11)
    ax3a.grid(axis="x", alpha=0.3)

    colors_z = ["#27ae60" if v >= 0 else "#e74c3c" for v in cluster_info["best_z"]]
    ax3b.barh(y, cluster_info["best_z"], color=colors_z, alpha=0.85)
    ax3b.axvline(0, color="black", linewidth=0.8)
    ax3b.set_yticks(y)
    ax3b.set_yticklabels([f"Cluster {c}" for c in cluster_info["cluster"]], fontsize=8)
    ax3b.set_xlabel("Best feature Z-score (combined)", fontsize=10)
    ax3b.set_title("Best feature importance per cluster", fontsize=11)
    ax3b.grid(axis="x", alpha=0.3)

    plt.suptitle(
        f"Cluster overview — {n_clusters} clusters from {len(feat_names)} features",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cluster_overview.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: cluster_overview.png")

    # ── Console summary ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Found {n_clusters} clusters from {len(feat_names)} features")
    print(f"Largest clusters:")
    for cid in cluster_sizes.head(8).index:
        sub  = assign[assign["cluster"] == cid]
        best = sub.loc[sub["z_combined"].idxmax(), "feature_name"] if "z_combined" in sub else sub.iloc[0]["feature_name"]
        print(f"  Cluster {cid:>2}: {len(sub):>3} features — best: {best}")

    print(f"\nSingle-feature clusters (unique, not correlated with others):")
    solo = cluster_sizes[cluster_sizes == 1]
    for cid in solo.index:
        name = assign[assign["cluster"] == cid].iloc[0]["feature_name"]
        print(f"  Cluster {cid}: {name}")


if __name__ == "__main__":
    main()
