"""
Generates 153 scatter plots (baseline vs ablated predictions) grouped by impact.
Reads from ablation_output/ — run ablation_pretrained.py first.

Groups (threshold = THRESHOLD):
  plots_hurt.png      — removal hurts model  (delta < -THRESHOLD)
  plots_no_change.png — removal has no effect (|delta| <= THRESHOLD)
  plots_improved.png  — removal improves model (delta > +THRESHOLD)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

OUT_DIR   = Path(__file__).resolve().parent / "ablation_output"
THRESHOLD = 0.001   # |delta| <= this → "no change"
NCOLS     = 5


def plot_group(group_df, ablated_df, y_pred_base, base_r, title, color, out_path):
    n = len(group_df)
    if n == 0:
        print(f"  (empty group — skipping {out_path.name})")
        return

    nrows = (n + NCOLS - 1) // NCOLS
    fig, axes = plt.subplots(nrows, NCOLS, figsize=(NCOLS * 4, nrows * 3.8))
    axes_flat = np.array(axes).flatten()

    for ax, row in zip(axes_flat, group_df.itertuples()):
        col = f"no_{row.feature_name}"
        abl = ablated_df[col].values

        ax.scatter(y_pred_base, abl, alpha=0.25, s=4, color=color)
        lo = min(y_pred_base.min(), abl.min())
        hi = max(y_pred_base.max(), abl.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.7)
        ax.set_xlabel("Baseline", fontsize=7)
        ax.set_ylabel("Ablated", fontsize=7)
        ax.tick_params(labelsize=6)
        sign = "+" if row.delta >= 0 else ""
        ax.set_title(
            f"[{row.feature_idx}] {row.feature_name}\n"
            f"r: {base_r:.4f} → {row.pearson_r:.4f}  (Δ={sign}{row.delta:.4f})",
            fontsize=6.5,
        )

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(
        f"{title}  ({n} features out of 153)\n"
        f"Baseline Pearson r = {base_r:.4f}  |  threshold = ±{THRESHOLD}",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path.name}  ({n} plots)")


def main():
    print("Reading output files...")
    summary_df  = pd.read_csv(OUT_DIR / "ablation_summary.csv")
    ablated_df  = pd.read_csv(OUT_DIR / "ablated_predictions.csv")
    baseline_df = pd.read_csv(OUT_DIR / "baseline_predictions.csv")

    base_r      = float(pearsonr(baseline_df["true_score"], baseline_df["predicted_score"])[0])
    y_pred_base = ablated_df["baseline"].values

    print(f"Baseline Pearson r = {base_r:.4f}")
    print(f"Total features: {len(summary_df)}")

    hurt      = summary_df[summary_df["delta"] < -THRESHOLD].sort_values("delta")
    no_change = summary_df[summary_df["delta"].abs() <= THRESHOLD].sort_values("delta")
    improved  = summary_df[summary_df["delta"] > THRESHOLD].sort_values("delta", ascending=False)

    print(f"\nGroups (threshold ±{THRESHOLD}):")
    print(f"  Hurt     (removal hurts):    {len(hurt)}")
    print(f"  No change:                   {len(no_change)}")
    print(f"  Improved (removal improves): {len(improved)}")

    print("\nGenerating plots...")
    plot_group(
        hurt, ablated_df, y_pred_base, base_r,
        "Removal HURTS the model (delta < 0)",
        "crimson",
        OUT_DIR / "plots_hurt.png",
    )
    plot_group(
        no_change, ablated_df, y_pred_base, base_r,
        "Removal has NO MEANINGFUL EFFECT on the model",
        "steelblue",
        OUT_DIR / "plots_no_change.png",
    )
    plot_group(
        improved, ablated_df, y_pred_base, base_r,
        "Removal IMPROVES the model (delta > 0)",
        "seagreen",
        OUT_DIR / "plots_improved.png",
    )

    print("\nDone. Files saved in:", OUT_DIR)
    print("\nFeatures that improve the model when removed:")
    if len(improved) > 0:
        print(improved.to_string(index=False))
    else:
        print("  (none)")


if __name__ == "__main__":
    main()
