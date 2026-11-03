"""
Contradiction analysis: SHAP Z-score vs Ablation Z-score.

Quadrant definitions:
  Q1 top-right:    both agree → IMPORTANT  (z_abl > 0, z_shap > 0)
  Q2 top-left:     SHAP says important, Ablation says noisy
                   → feature correlates with quality but model doesn't need it
                      (likely redundant with other features)
  Q3 bottom-left:  both agree → NOISY      (z_abl < 0, z_shap < 0)
  Q4 bottom-right: Ablation says important, SHAP says noisy
                   → model depends on it but it doesn't correlate well with quality
                      (may capture edge cases or acts as a stabilizer)
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = Path(__file__).resolve().parent / "ablation_output"

df = pd.read_csv(OUT_DIR / "impact_zscore.csv")

# ── Quadrant assignment ───────────────────────────────────────────────────────
def quadrant(row):
    a, s = row["z_ablation"], row["z_shap"]
    if a >= 0 and s >= 0: return "Q1: Both agree — Important"
    if a <  0 and s >= 0: return "Q2: SHAP↑ Ablation↓ — Redundant?"
    if a <  0 and s <  0: return "Q3: Both agree — Noisy"
    return                        "Q4: Ablation↑ SHAP↓ — Hidden importance?"

df["quadrant"] = df.apply(quadrant, axis=1)
df["contradiction_score"] = (df["z_ablation"] - df["z_shap"]).abs()

Q_COLORS = {
    "Q1: Both agree — Important":        "#27ae60",
    "Q2: SHAP↑ Ablation↓ — Redundant?": "#8e44ad",
    "Q3: Both agree — Noisy":            "#e74c3c",
    "Q4: Ablation↑ SHAP↓ — Hidden importance?": "#e67e22",
}

# ── Scatter plot ──────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 11))

for q, color in Q_COLORS.items():
    sub = df[df["quadrant"] == q]
    ax.scatter(sub["z_ablation"], sub["z_shap"],
               c=color, s=60, alpha=0.8, label=f"{q}  (n={len(sub)})", zorder=3)

# quadrant lines
ax.axvline(0, color="black", linewidth=1.0, alpha=0.5)
ax.axhline(0, color="black", linewidth=1.0, alpha=0.5)

# quadrant background shading
xlim = (-5, 11)
ylim = (-5, 5.5)
ax.set_xlim(xlim)
ax.set_ylim(ylim)
ax.fill_betweenx([0, ylim[1]], xlim[0], 0, color="#8e44ad", alpha=0.04)   # Q2
ax.fill_betweenx([ylim[0], 0], xlim[0], 0, color="#e74c3c", alpha=0.04)   # Q3
ax.fill_betweenx([0, ylim[1]], 0, xlim[1], color="#27ae60", alpha=0.04)   # Q1
ax.fill_betweenx([ylim[0], 0], 0, xlim[1], color="#e67e22", alpha=0.04)   # Q4

# quadrant labels
ax.text( 0.03,  0.97, "Q1\nBoth agree:\nImportant",     transform=ax.transAxes,
         fontsize=9, color="#27ae60", fontweight="bold", va="top")
ax.text( 0.03,  0.50, "Q2\nSHAP↑ Ablation↓\nRedundant?", transform=ax.transAxes,
         fontsize=9, color="#8e44ad", fontweight="bold", va="center")
ax.text( 0.60,  0.05, "Q4\nAblation↑ SHAP↓\nHidden importance?", transform=ax.transAxes,
         fontsize=9, color="#e67e22", fontweight="bold", va="bottom")
ax.text( 0.03,  0.05, "Q3\nBoth agree:\nNoisy",          transform=ax.transAxes,
         fontsize=9, color="#e74c3c", fontweight="bold", va="bottom")

# label top contradictions in Q2 and Q4
q2 = df[df["quadrant"] == "Q2: SHAP↑ Ablation↓ — Redundant?"].nlargest(8, "contradiction_score")
q4 = df[df["quadrant"] == "Q4: Ablation↑ SHAP↓ — Hidden importance?"].nlargest(8, "contradiction_score")

for _, row in pd.concat([q2, q4]).iterrows():
    ax.annotate(
        row["feature_name"],
        (row["z_ablation"], row["z_shap"]),
        fontsize=6.5,
        xytext=(6, 3), textcoords="offset points",
        color="black",
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.5),
    )

# also label top Q1 and Q3
q1_top = df[df["quadrant"] == "Q1: Both agree — Important"].nlargest(5, "z_combined")
q3_top = df[df["quadrant"] == "Q3: Both agree — Noisy"].nsmallest(5, "z_combined")
for _, row in pd.concat([q1_top, q3_top]).iterrows():
    ax.annotate(
        row["feature_name"],
        (row["z_ablation"], row["z_shap"]),
        fontsize=6.5,
        xytext=(6, 3), textcoords="offset points",
        color="black",
        arrowprops=dict(arrowstyle="-", color="gray", lw=0.5),
    )

ax.set_xlabel("Ablation Z-score  (positive = important by ablation)", fontsize=12)
ax.set_ylabel("SHAP Z-score  (positive = important by SHAP)", fontsize=12)
ax.set_title(
    "SHAP vs Ablation — Contradiction Map\n"
    "Each dot = one feature. Quadrant = agreement / disagreement type.",
    fontsize=13,
)
ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
ax.grid(alpha=0.2)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
out = OUT_DIR / "contradiction_scatter.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out.name}")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n── Quadrant summary ──────────────────────────────────────")
for q in Q_COLORS:
    sub = df[df["quadrant"] == q]
    print(f"  {q}: {len(sub)} features")

print("\n── Q2: SHAP says important, Ablation says noisy (top 10 by contradiction) ──")
q2_all = df[df["quadrant"] == "Q2: SHAP↑ Ablation↓ — Redundant?"].sort_values("contradiction_score", ascending=False)
print(q2_all[["feature_name","z_ablation","z_shap","z_combined"]].head(10).to_string(index=False))
print("  Interpretation: these features correlate with alignment quality but the model")
print("  doesn't strictly need them — their information is captured by other features.")

print("\n── Q4: Ablation says important, SHAP says noisy (top 10 by contradiction) ──")
q4_all = df[df["quadrant"] == "Q4: Ablation↑ SHAP↓ — Hidden importance?"].sort_values("contradiction_score", ascending=False)
print(q4_all[["feature_name","z_ablation","z_shap","z_combined"]].head(10).to_string(index=False))
print("  Interpretation: the model depends on these for stable predictions, but they don't")
print("  directly correlate with quality — possibly important for edge cases or calibration.")

df.to_csv(OUT_DIR / "contradiction_analysis.csv", index=False)
print(f"\nSaved: contradiction_analysis.csv")
