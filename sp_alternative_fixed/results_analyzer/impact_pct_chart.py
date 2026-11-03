"""
Feature importance via Z-score normalization — SHAP, Ablation, and Combined.

Both methods are first converted to Z-scores so they share the same scale:
  z_ablation_i = (-delta_i - mean(-delta)) / std(-delta)
                 positive → feature is important (removal hurts more than average)
                 negative → feature is noisy (removal hurts less / helps)

  z_shap_i     = (mean_shap_i - mean(mean_shap)) / std(mean_shap)
                 signed: positive = pushes predictions up, negative = down

  combined_z_i = (z_ablation_i + z_shap_i) / 2
                 units: standard deviations from average feature importance
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR      = Path(__file__).resolve().parent / "ablation_output"
PRED_DIR     = Path(__file__).resolve().parents[1] / "example_data" / "predictions"

# ── Load data ─────────────────────────────────────────────────────────────────
abl  = pd.read_csv(OUT_DIR / "ablation_summary.csv")
shap = pd.read_csv(PRED_DIR / "shap_23410.csv")
shap["feature_name"] = shap["feature"].str.replace("_rank$", "", regex=True)

# ── Z-score each method independently ────────────────────────────────────────
abl_imp = -abl["delta"]                          # positive = important
abl["z_ablation"] = (abl_imp - abl_imp.mean()) / abl_imp.std()

shap_imp = shap["mean_shap"]                     # signed SHAP value
shap["z_shap"] = (shap_imp - shap_imp.mean()) / shap_imp.std()

df = pd.merge(
    abl[["feature_name", "z_ablation", "delta"]],
    shap[["feature_name", "z_shap", "mean_abs_shap", "mean_shap"]],
    on="feature_name",
)
df["z_combined"] = (df["z_ablation"] + df["z_shap"]) / 2
df = df.sort_values("z_combined", ascending=True).reset_index(drop=True)

df.to_csv(OUT_DIR / "impact_zscore.csv", index=False)
print(f"Saved: impact_zscore.csv  ({len(df)} features)")

# ── Plot: all 153 features ────────────────────────────────────────────────────
n = len(df)
bar_h = 0.25
y = np.arange(n)

fig, ax = plt.subplots(figsize=(13, n * 0.28 + 3))

ax.barh(y + bar_h, df["z_ablation"], height=bar_h,
        color=["#c0392b" if v >= 0 else "#e67e73" for v in df["z_ablation"]],
        alpha=0.85)
ax.barh(y,          df["z_shap"],     height=bar_h,
        color=["#2980b9" if v >= 0 else "#7fb3d3" for v in df["z_shap"]],
        alpha=0.85)
ax.barh(y - bar_h, df["z_combined"], height=bar_h,
        color=["#27ae60" if v >= 0 else "#82c99a" for v in df["z_combined"]],
        alpha=0.85)

ax.axvline(0, color="black", linewidth=0.9)
ax.set_yticks(y)
ax.set_yticklabels(df["feature_name"], fontsize=5.5)
ax.set_xlabel("Z-score (standard deviations from mean — positive = important, negative = noisy)", fontsize=11)
ax.set_title(
    f"Feature importance — Z-score normalized (Ablation vs SHAP vs Combined)\n"
    f"{n} features  |  Sorted by combined Z-score",
    fontsize=12,
)

legend_handles = [
    mpatches.Patch(color="#c0392b", label="Ablation Z-score"),
    mpatches.Patch(color="#2980b9", label="SHAP Z-score"),
    mpatches.Patch(color="#27ae60", label="Combined Z-score (average)"),
    mpatches.Patch(color="#cccccc", label="Light shade = below average (noisy)"),
]
ax.legend(handles=legend_handles, loc="lower right", fontsize=8)
ax.grid(axis="x", alpha=0.25)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
out = OUT_DIR / "impact_zscore_chart.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: impact_zscore_chart.png")

# ── Top 30 chart (top 15 most impactful + top 15 most noisy) ─────────────────
top15   = df.tail(15).copy()
noisy15 = df.head(15).copy()
df30 = pd.concat([noisy15, top15]).reset_index(drop=True)

n30   = len(df30)
y30   = np.arange(n30)
fig2, ax3 = plt.subplots(figsize=(13, n30 * 0.55 + 3))

ax3.barh(y30 + bar_h, df30["z_ablation"], height=bar_h,
         color=["#c0392b" if v >= 0 else "#e67e73" for v in df30["z_ablation"]],
         alpha=0.85)
ax3.barh(y30,          df30["z_shap"],     height=bar_h,
         color=["#2980b9" if v >= 0 else "#7fb3d3" for v in df30["z_shap"]],
         alpha=0.85)
ax3.barh(y30 - bar_h, df30["z_combined"], height=bar_h,
         color=["#27ae60" if v >= 0 else "#82c99a" for v in df30["z_combined"]],
         alpha=0.85)

ax3.axvline(0, color="black", linewidth=0.9)
ax3.axhline(14.5, color="gray", linewidth=1.2, linestyle="--", alpha=0.6)
ax3.text(-0.15, 14.7, "← noisy  |  impactful →", fontsize=8, color="gray", va="bottom")

ax3.set_yticks(y30)
ax3.set_yticklabels(df30["feature_name"], fontsize=9)
ax3.set_xlabel("Z-score (standard deviations from mean — positive = important, negative = noisy)", fontsize=11)
ax3.set_title(
    "Top 15 most impactful + Top 15 most noisy features\n"
    "Z-score normalized — both methods on the same scale",
    fontsize=13,
)

legend_handles2 = [
    mpatches.Patch(color="#c0392b", label="Ablation Z-score"),
    mpatches.Patch(color="#2980b9", label="SHAP Z-score"),
    mpatches.Patch(color="#27ae60", label="Combined Z-score (average)"),
    mpatches.Patch(color="#cccccc", label="Light shade = below average (noisy)"),
]
ax3.legend(handles=legend_handles2, loc="lower right", fontsize=9)
ax3.grid(axis="x", alpha=0.25)
for spine in ["top", "right"]:
    ax3.spines[spine].set_visible(False)

plt.tight_layout()
out30 = OUT_DIR / "impact_zscore_top30.png"
plt.savefig(out30, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: impact_zscore_top30.png")

# ── Print top/bottom 10 ───────────────────────────────────────────────────────
print(f"\nTop 10 most impactful (combined Z-score):")
print(df.tail(10)[["feature_name","z_ablation","z_shap","z_combined"]].iloc[::-1].to_string(index=False))
print(f"\nTop 10 most noisy (combined Z-score):")
print(df.head(10)[["feature_name","z_ablation","z_shap","z_combined"]].to_string(index=False))
