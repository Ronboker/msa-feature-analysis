"""
Compare SHAP vs Ablation feature rankings.

Outputs (in ablation_output/):
  comparison_scatter.png   — scatter: SHAP rank vs Ablation rank for all 153 features
  comparison_bump.png      — bump chart: top 30 features showing rank shift between methods
  comparison_table.csv     — full table with both ranks + agreement score
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

PREDICTIONS_DIR = Path(__file__).resolve().parents[1] / "example_data" / "predictions"
ABLATION_DIR    = Path(__file__).resolve().parent / "ablation_output"
OUT_DIR         = ABLATION_DIR
ABLATION_THRESHOLD = 0.001   # same threshold used before

SHAP_CSV     = PREDICTIONS_DIR / "shap_23410.csv"
ABLATION_CSV = ABLATION_DIR / "ablation_summary.csv"


def load_and_merge() -> pd.DataFrame:
    shap_df = pd.read_csv(SHAP_CSV)
    shap_df["feature_name"] = shap_df["feature"].str.replace("_rank$", "", regex=True)
    shap_df = shap_df.rename(columns={"rank": "shap_rank", "mean_abs_shap": "shap_score"})

    abl_df = pd.read_csv(ABLATION_CSV)
    abl_df = abl_df.sort_values("delta")
    abl_df["abl_rank"] = range(1, len(abl_df) + 1)

    merged = pd.merge(
        shap_df[["feature_name", "shap_rank", "shap_score"]],
        abl_df[["feature_name", "abl_rank", "delta", "pearson_r"]],
        on="feature_name",
        how="inner",
    )

    merged["rank_diff"] = merged["abl_rank"] - merged["shap_rank"]
    merged["abs_rank_diff"] = merged["rank_diff"].abs()

    def abl_group(delta):
        if delta < -ABLATION_THRESHOLD:  return "hurts"
        if delta >  ABLATION_THRESHOLD:  return "improves"
        return "no_effect"

    merged["abl_group"] = merged["delta"].apply(abl_group)
    merged = merged.sort_values("shap_rank").reset_index(drop=True)
    return merged


GROUP_COLORS = {"hurts": "#c0392b", "no_effect": "#2980b9", "improves": "#27ae60"}
GROUP_LABELS = {
    "hurts":     "Removal HURTS  (important feature)",
    "no_effect": "Removal: no effect",
    "improves":  "Removal IMPROVES (noisy feature)",
}


# ── Plot 1: Scatter — SHAP rank vs Ablation rank ──────────────────────────────

def plot_scatter(df: pd.DataFrame):
    n = len(df)
    fig, ax = plt.subplots(figsize=(10, 10))

    for group, color in GROUP_COLORS.items():
        sub = df[df["abl_group"] == group]
        ax.scatter(sub["shap_rank"], sub["abl_rank"],
                   c=color, s=55, alpha=0.75, label=GROUP_LABELS[group], zorder=3)

    # diagonal = perfect agreement
    ax.plot([1, n], [1, n], "k--", linewidth=0.8, alpha=0.5, label="Perfect agreement")

    # label top features (top 10 SHAP or top 10 ablation)
    top_mask = (df["shap_rank"] <= 10) | (df["abl_rank"] <= 10)
    for _, row in df[top_mask].iterrows():
        ax.annotate(
            row["feature_name"],
            (row["shap_rank"], row["abl_rank"]),
            fontsize=6.5, ha="left", va="bottom",
            xytext=(4, 3), textcoords="offset points",
            color="black",
        )

    # label biggest disagreements (abs_rank_diff > 50)
    big_disagree = df[df["abs_rank_diff"] > 50]
    for _, row in big_disagree.iterrows():
        if not top_mask.loc[row.name]:
            ax.annotate(
                row["feature_name"],
                (row["shap_rank"], row["abl_rank"]),
                fontsize=6, ha="right", va="top",
                xytext=(-4, -3), textcoords="offset points",
                color="gray",
            )

    ax.set_xlabel("SHAP rank  (1 = most important by SHAP)", fontsize=12)
    ax.set_ylabel("Ablation rank  (1 = biggest drop when removed)", fontsize=12)
    ax.set_title(
        "SHAP vs Ablation — feature ranking comparison\n"
        f"{n} features  |  Combined dataset (23410 + 348262)\n"
        "Points on the diagonal = both methods agree",
        fontsize=12,
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim(0, n + 2)
    ax.set_ylim(0, n + 2)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out = OUT_DIR / "comparison_scatter.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out.name}")


# ── Plot 2: Bump chart — top 30 by SHAP rank ─────────────────────────────────

def plot_bump(df: pd.DataFrame, top_n: int = 30):
    top = df[df["shap_rank"] <= top_n].sort_values("shap_rank").copy()

    fig, ax = plt.subplots(figsize=(12, 14))

    # X positions: 0 = SHAP column, 1 = Ablation column
    for _, row in top.iterrows():
        color = GROUP_COLORS[row["abl_group"]]
        diff  = row["abs_rank_diff"]
        lw    = 2.5 if diff > 30 else (1.8 if diff > 15 else 1.2)
        alpha = 1.0 if diff > 15 else 0.6

        ax.plot([0, 1], [row["shap_rank"], row["abl_rank"]],
                color=color, linewidth=lw, alpha=alpha, solid_capstyle="round")

        # dots
        ax.scatter(0, row["shap_rank"], color=color, s=60, zorder=5)
        ax.scatter(1, row["abl_rank"],  color=color, s=60, zorder=5)

        # left label (SHAP side)
        ax.text(-0.03, row["shap_rank"],
                f"{int(row['shap_rank']):>3}. {row['feature_name']}",
                ha="right", va="center", fontsize=7.5)

        # right label (Ablation side) — only if rank ≤ top_n*1.5 (still visible range)
        if row["abl_rank"] <= top_n * 2:
            diff_str = f"({row['rank_diff']:+d})" if row["abs_rank_diff"] > 5 else ""
            ax.text(1.03, row["abl_rank"],
                    f"{int(row['abl_rank']):>3}. {row['feature_name']} {diff_str}",
                    ha="left", va="center", fontsize=7.5)

    ax.set_xlim(-0.6, 1.6)
    max_rank = max(top["shap_rank"].max(), top["abl_rank"].max()) + 2
    ax.set_ylim(max_rank + 1, 0)   # inverted: rank 1 at top

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["SHAP ranking", "Ablation ranking"], fontsize=13, fontweight="bold")
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], color=c, linewidth=2.5, label=GROUP_LABELS[g])
        for g, c in GROUP_COLORS.items()
    ]
    ax.legend(handles=legend_handles, loc="lower center",
              bbox_to_anchor=(0.5, -0.04), fontsize=9, ncol=3)

    ax.set_title(
        f"Top {top_n} features by SHAP ranking — rank shift to Ablation\n"
        "Thicker / more opaque lines = larger disagreement between methods",
        fontsize=12, pad=14,
    )

    plt.tight_layout()
    out = OUT_DIR / "comparison_bump.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading SHAP and Ablation results...")
    df = load_and_merge()
    print(f"Matched {len(df)} features")

    df.to_csv(OUT_DIR / "comparison_table.csv", index=False)
    print("Saved: comparison_table.csv")

    print("\nTop 10 by SHAP:")
    print(df.head(10)[["shap_rank", "abl_rank", "rank_diff", "feature_name", "abl_group"]].to_string(index=False))

    print("\nBiggest disagreements (|rank_diff| > 40):")
    big = df[df["abs_rank_diff"] > 40].sort_values("abs_rank_diff", ascending=False)
    print(big[["shap_rank", "abl_rank", "rank_diff", "feature_name", "abl_group"]].to_string(index=False))

    plot_scatter(df)
    plot_bump(df, top_n=30)
    print("\nDone.")


if __name__ == "__main__":
    main()
