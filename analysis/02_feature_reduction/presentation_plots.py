"""
Presentation-quality summary plots for the MSA feature reduction study.

Three figures:
  1. presentation_performance.png  — Feature count vs Pearson r (bar + line)
  2. presentation_power.png        — Feature importance power distribution (pie + bar)
  3. presentation_agreement.png    — DL vs RF rank agreement heatmap
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from scipy.stats import pearsonr, spearmanr

OUT_DIR    = Path(__file__).resolve().parent / "ablation_output" / "presentation"
ABL_RF_CSV = Path(__file__).resolve().parent / "ablation_output" / \
             "reduced_pipeline_imputation" / "imputation_ablation_reduced.csv"
ABL_DL_CSV = Path(__file__).resolve().parent / "ablation_output" / \
             "imputation_ablation_results.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_TITLE  = 16
FONT_LABEL  = 13
FONT_TICK   = 11
FONT_ANNOT  = 12

plt.rcParams.update({
    "font.family":  "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — Feature reduction vs performance
# ─────────────────────────────────────────────────────────────────────────────

def fig_performance() -> None:
    models  = ["Baseline\n(156 features)", "Pipeline 1\nUnified score\n(42 features)",
               "Pipeline 2\nImputation score\n(42 features)"]
    r_vals  = [0.9318, 0.9225, 0.9205]
    n_feats = [156, 42, 42]
    colors  = ["#2c3e50", "#27ae60", "#2980b9"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                             gridspec_kw={"width_ratios": [1.6, 1]})

    # ── Left: dual-axis — bar (r) + line (feature count) ─────────────────────
    ax   = axes[0]
    ax2  = ax.twinx()
    x    = np.arange(len(models))
    bars = ax.bar(x, r_vals, color=colors, alpha=0.88, width=0.55, zorder=3)
    ax.set_ylim(0.87, 0.96)
    ax.set_yticks(np.arange(0.87, 0.965, 0.01))
    ax.set_ylabel("Pearson r  (test set)", fontsize=FONT_LABEL, color="#2c3e50")
    ax.tick_params(axis="y", labelcolor="#2c3e50", labelsize=FONT_TICK)

    ax2.plot(x, n_feats, "D--", color="#e74c3c", linewidth=2.2,
             markersize=9, zorder=5, label="# features")
    ax2.set_ylim(0, 220)
    ax2.set_ylabel("Number of features", fontsize=FONT_LABEL, color="#e74c3c")
    ax2.tick_params(axis="y", labelcolor="#e74c3c", labelsize=FONT_TICK)

    for bar, val, n in zip(bars, r_vals, n_feats):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.0012,
                f"r = {val:.4f}", ha="center", va="bottom",
                fontsize=FONT_ANNOT, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.25", fc=bar.get_facecolor(),
                          alpha=0.85, lw=0))
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 n + 7, str(n), ha="center", fontsize=FONT_ANNOT,
                 color="#e74c3c", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=FONT_TICK)
    ax.set_title("Feature count vs Model performance\n"
                 "73% feature reduction — negligible performance drop",
                 fontsize=FONT_TITLE, pad=12)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax2.legend(fontsize=FONT_TICK, loc="upper right")

    # Annotation arrow: feature drop
    ax2.annotate("", xy=(1, 42), xytext=(0, 156),
                 arrowprops=dict(arrowstyle="-|>", color="#e74c3c",
                                 lw=2, mutation_scale=18))
    ax2.text(0.52, 105, "−73%\nfeatures", color="#e74c3c",
             fontsize=12, fontweight="bold", ha="center")

    # ── Right: Δr cost bar ────────────────────────────────────────────────────
    ax3   = axes[1]
    delta = [r - r_vals[0] for r in r_vals]
    bcolors = ["#bdc3c7", "#27ae60", "#2980b9"]
    b2    = ax3.bar(x, delta, color=bcolors, alpha=0.85, width=0.55)
    ax3.axhline(0, color="black", linewidth=1)
    ax3.set_ylim(-0.025, 0.008)
    ax3.set_yticks(np.arange(-0.025, 0.009, 0.005))
    ax3.set_ylabel("Δr  (vs baseline)", fontsize=FONT_LABEL)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["Baseline", "Pipeline 1\n(Unified)", "Pipeline 2\n(Imputation)"],
                        fontsize=FONT_TICK)
    ax3.set_title("Performance cost\nof feature removal", fontsize=FONT_TITLE, pad=12)
    ax3.grid(axis="y", alpha=0.25)
    for bar, d in zip(b2, delta):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 d - 0.001 if d < 0 else d + 0.0003,
                 f"{d:+.4f}", ha="center", va="top" if d < 0 else "bottom",
                 fontsize=FONT_ANNOT, fontweight="bold")

    plt.suptitle("Feature Reduction Pipeline — Summary of Results",
                 fontsize=FONT_TITLE + 2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "presentation_performance.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved: presentation_performance.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — Feature importance power distribution
# ─────────────────────────────────────────────────────────────────────────────

def fig_power() -> None:
    abl = pd.read_csv(ABL_RF_CSV).sort_values("delta")

    # compute "importance magnitude" = -delta (positive = important)
    abl["importance"] = -abl["delta"]
    # clip negatives to 0 for display (features that help when imputed → don't display as negative slice)
    abl["importance_clipped"] = abl["importance"].clip(lower=0)
    total = abl["importance_clipped"].sum()
    abl["pct"] = 100 * abl["importance_clipped"] / (total + 1e-9)

    # Classify: top2 individually, rest grouped
    top2  = abl.nlargest(2, "importance")
    rest  = abl[~abl["feature"].isin(top2["feature"])]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # ── Left: Pie chart ───────────────────────────────────────────────────────
    ax = axes[0]
    labels_pie = [top2.iloc[0]["feature"],
                  top2.iloc[1]["feature"],
                  f"Other 40 features\n({len(rest)} total)"]
    sizes = [top2.iloc[0]["pct"],
             top2.iloc[1]["pct"],
             rest["pct"].sum()]
    colors_pie = ["#1a7a4a", "#2980b9", "#bdc3c7"]
    explode    = [0.07, 0.04, 0]

    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, colors=colors_pie, explode=explode,
        autopct=lambda p: f"{p:.1f}%" if p > 1 else "",
        startangle=140, pctdistance=0.72,
        wedgeprops=dict(linewidth=1.5, edgecolor="white"),
    )
    for at in autotexts:
        at.set_fontsize(13)
        at.set_fontweight("bold")

    legend_handles = [
        mpatches.Patch(color=colors_pie[0], label=f"ssp_from_true  ({sizes[0]:.1f}%)"),
        mpatches.Patch(color=colors_pie[1], label=f"sp_match_PAM250  ({sizes[1]:.1f}%)"),
        mpatches.Patch(color=colors_pie[2], label=f"Other 40 features  ({sizes[2]:.1f}%)"),
    ]
    ax.legend(handles=legend_handles, loc="lower center",
              bbox_to_anchor=(0.5, -0.12), fontsize=12, frameon=False)
    ax.set_title("Signal power distribution\nacross 42 retained features",
                 fontsize=FONT_TITLE, pad=14)

    # ── Right: Horizontal bar — all 42, top 2 highlighted ────────────────────
    ax2   = axes[1]
    data  = abl.sort_values("delta")
    y     = np.arange(len(data))
    bar_colors = []
    for f in data["feature"]:
        if f == top2.iloc[0]["feature"]:    bar_colors.append("#1a7a4a")
        elif f == top2.iloc[1]["feature"]:  bar_colors.append("#2980b9")
        else:                               bar_colors.append("#bdc3c7")

    ax2.barh(y, data["delta"], color=bar_colors, alpha=0.88, height=0.72)
    ax2.axvline(0, color="black", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(data["feature"], fontsize=7.5)
    ax2.set_xlabel("Δr  (feature → mean)   negative = feature is important",
                   fontsize=FONT_LABEL)
    ax2.set_title("Mean-imputation ablation Δr\nper feature (42 representatives)",
                  fontsize=FONT_TITLE, pad=14)
    ax2.grid(axis="x", alpha=0.2)

    # annotate top 2
    for i, (_, row) in enumerate(top2.iterrows()):
        idx = data[data["feature"] == row["feature"]].index[0]
        pos = data.index.get_loc(idx)
        ax2.text(row["delta"] - 0.0005, pos,
                 f"  Δr = {row['delta']:.4f}",
                 va="center", ha="right", fontsize=10, fontweight="bold",
                 color="#1a7a4a" if i == 0 else "#2980b9")

    plt.suptitle("Feature Importance — Signal Concentration in 42 Representatives",
                 fontsize=FONT_TITLE + 2, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "presentation_power.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved: presentation_power.png")


# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — DL vs RF rank agreement
# ─────────────────────────────────────────────────────────────────────────────

def fig_agreement() -> None:
    abl_rf = pd.read_csv(ABL_RF_CSV).rename(
        columns={"feature": "feature_name", "delta": "delta_rf"})
    abl_dl = pd.read_csv(ABL_DL_CSV)[["feature_name", "delta_imputation"]]

    merged = abl_rf.merge(abl_dl, on="feature_name", how="inner")
    r_val, _  = pearsonr(merged["delta_dl"] if "delta_dl" in merged.columns
                         else merged["delta_imputation"], merged["delta_rf"])
    rho, _    = spearmanr(merged["delta_imputation"], merged["delta_rf"])
    r_val, _  = pearsonr(merged["delta_imputation"], merged["delta_rf"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6),
                             gridspec_kw={"width_ratios": [1, 1.4]})

    # ── Left: 2×2 heatmap of method × model agreement ────────────────────────
    ax  = axes[0]
    mat = np.array([[1.00, round(r_val, 3)],
                    [round(r_val, 3), 1.00]])
    row_labels = ["DL model\n(imputation ablation)", "RF model\n(imputation ablation)"]
    col_labels = ["DL model\n(imputation ablation)", "RF model\n(imputation ablation)"]

    im = ax.imshow(mat, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(col_labels, fontsize=11)
    ax.set_yticklabels(row_labels, fontsize=11)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")

    for i in range(2):
        for j in range(2):
            val   = mat[i, j]
            color = "white" if abs(val) < 0.3 else "black"
            label = f"{val:.3f}" if not (i == j) else "1.000\n(self)"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=16 if i == j else 20,
                    fontweight="bold", color="black")

    plt.colorbar(im, ax=ax, shrink=0.7, label="Pearson r")
    ax.set_title("Feature importance rank agreement\nDL model vs Random Forest",
                 fontsize=FONT_TITLE, pad=28)

    # Interpretation box
    ax.text(0.5, -0.22,
            "r ≈ 0  →  Feature importance is architecture-dependent.\n"
            "The DL model (trained on all OrthoMAM families) and the RF model\n"
            "(trained from scratch on one family) learn different representations.",
            transform=ax.transAxes, ha="center", va="top", fontsize=10,
            style="italic", color="#555555",
            bbox=dict(boxstyle="round,pad=0.5", fc="#f8f8f8", lw=0.8))

    # ── Right: scatter with identity line ─────────────────────────────────────
    ax2 = axes[1]
    ax2.scatter(merged["delta_imputation"], merged["delta_rf"],
                alpha=0.65, s=60, color="#8e44ad", edgecolors="white",
                linewidth=0.6, zorder=3)

    lim = max(merged[["delta_imputation", "delta_rf"]].abs().max()) * 1.2
    ax2.plot([-lim, lim], [-lim, lim], "k--", linewidth=1, alpha=0.3,
             label="Perfect agreement")
    ax2.axhline(0, color="gray", linewidth=0.5, alpha=0.4)
    ax2.axvline(0, color="gray", linewidth=0.5, alpha=0.4)

    # label outliers (top 3 by RF importance)
    top3 = merged.nsmallest(3, "delta_rf")
    for _, row in top3.iterrows():
        ax2.annotate(row["feature_name"],
                     (row["delta_imputation"], row["delta_rf"]),
                     fontsize=8.5, xytext=(-6, 8), textcoords="offset points",
                     color="#1a7a4a", fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color="#1a7a4a",
                                     lw=0.8, alpha=0.6))

    ax2.set_xlabel("Δr  DL model  (imputation ablation)", fontsize=FONT_LABEL)
    ax2.set_ylabel("Δr  Random Forest  (imputation ablation)", fontsize=FONT_LABEL)
    ax2.set_title(f"DL vs RF — imputation ablation deltas\n"
                  f"Pearson r = {r_val:.3f}  |  Spearman ρ = {rho:.3f}",
                  fontsize=FONT_TITLE, pad=12)
    ax2.legend(fontsize=FONT_TICK)
    ax2.grid(alpha=0.2)

    # Quadrant labels
    ax2.text( lim*0.6,  lim*0.75, "Both say\nNOISY",   fontsize=10,
              ha="center", color="#e74c3c", alpha=0.55, style="italic")
    ax2.text(-lim*0.6, -lim*0.75, "Both say\nIMPORTANT", fontsize=10,
              ha="center", color="#27ae60", alpha=0.55, style="italic")
    ax2.text( lim*0.6, -lim*0.75, "RF: important\nDL: noisy", fontsize=9,
              ha="center", color="#8e44ad", alpha=0.55, style="italic")
    ax2.text(-lim*0.6,  lim*0.75, "DL: important\nRF: noisy", fontsize=9,
              ha="center", color="#8e44ad", alpha=0.55, style="italic")

    plt.suptitle("Architecture Dependence of Feature Importance\n"
                 "DL (OrthoMAM-trained) vs Random Forest (single-family)",
                 fontsize=FONT_TITLE + 2, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "presentation_agreement.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved: presentation_agreement.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating presentation figures...")
    fig_performance()
    fig_power()
    fig_agreement()
    print(f"\nAll figures saved to: {OUT_DIR}")
