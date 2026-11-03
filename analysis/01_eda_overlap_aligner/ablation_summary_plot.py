"""
Summary plot: all 153 features, colored by impact group, sorted by delta.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR   = Path(__file__).resolve().parent / "ablation_output"
THRESHOLD = 0.001

summary_df = pd.read_csv(OUT_DIR / "ablation_summary.csv")
summary_df = summary_df.sort_values("delta")   # most negative → top

def group(delta):
    if delta < -THRESHOLD:  return "Hurts model"
    if delta >  THRESHOLD:  return "Improves model"
    return "No effect"

def color(delta):
    if delta < -THRESHOLD:  return "crimson"
    if delta >  THRESHOLD:  return "seagreen"
    return "steelblue"

summary_df["group"] = summary_df["delta"].apply(group)
summary_df["color"] = summary_df["delta"].apply(color)

labels = [f"[{r.feature_idx}] {r.feature_name}" for r in summary_df.itertuples()]

n = len(summary_df)
fig, ax = plt.subplots(figsize=(13, n * 0.22 + 2))

bars = ax.barh(
    range(n),
    summary_df["delta"].values,
    color=summary_df["color"].values,
    edgecolor="none",
    height=0.75,
)

# value labels
for i, (bar, row) in enumerate(zip(bars, summary_df.itertuples())):
    w = bar.get_width()
    ha = "left" if w >= 0 else "right"
    offset = 0.0003 if w >= 0 else -0.0003
    ax.text(w + offset, bar.get_y() + bar.get_height() / 2,
            f"{row.delta:+.4f}", va="center", ha=ha, fontsize=5.5,
            color="black")

ax.set_yticks(range(n))
ax.set_yticklabels(labels, fontsize=6)
ax.axvline(0, color="black", linewidth=1.0)
ax.axvline(-THRESHOLD, color="gray", linewidth=0.6, linestyle="--")
ax.axvline( THRESHOLD, color="gray", linewidth=0.6, linestyle="--")
ax.set_xlabel("Δ Pearson r  (ablated − baseline)", fontsize=11)
ax.set_title(
    f"Feature importance — weight zeroing ablation\n"
    f"153 features  |  Baseline Pearson r = 0.9290  |  threshold = ±{THRESHOLD}\n"
    f"Red = hurts ({(summary_df['group']=='Hurts model').sum()})  "
    f"Blue = no effect ({(summary_df['group']=='No effect').sum()})  "
    f"Green = improves ({(summary_df['group']=='Improves model').sum()})",
    fontsize=11,
)

legend = [
    mpatches.Patch(color="crimson",   label=f"Hurts model  (delta < −{THRESHOLD})"),
    mpatches.Patch(color="steelblue", label=f"No effect    (|delta| ≤ {THRESHOLD})"),
    mpatches.Patch(color="seagreen",  label=f"Improves model (delta > +{THRESHOLD})"),
]
ax.legend(handles=legend, loc="lower right", fontsize=8)
ax.invert_yaxis()

plt.tight_layout()
out = OUT_DIR / "ablation_summary_all_features.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
