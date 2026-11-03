"""
Agreement matrix: SHAP group vs Ablation group.
Shows how many features each pair of methods classify the same way,
and how many they contradict.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "ablation_output"

df = pd.read_csv(OUT_DIR / "comparison_table.csv")

# ── Define SHAP groups (by rank thirds, matching ablation sizes roughly) ──────
def shap_group(rank):
    if rank <= 51:   return "important"
    if rank <= 128:  return "neutral"
    return "noisy"

df["shap_group"] = df["shap_rank"].apply(shap_group)

ORDER  = ["important", "neutral", "noisy"]
LABELS = {
    "important": "Important",
    "neutral":   "Neutral",
    "noisy":     "Noisy",
}
CELL_COLORS = {
    ("important", "important"): "#27ae60",   # agree — important
    ("neutral",   "neutral"):   "#27ae60",   # agree — neutral
    ("noisy",     "noisy"):     "#27ae60",   # agree — noisy
    # shap says important, abl disagrees
    ("important", "neutral"):   "#f39c12",
    ("important", "noisy"):     "#e74c3c",
    # shap says neutral, abl disagrees
    ("neutral",   "important"): "#f39c12",
    ("neutral",   "noisy"):     "#f39c12",
    # shap says noisy, abl disagrees
    ("noisy",     "important"): "#e74c3c",
    ("noisy",     "neutral"):   "#f39c12",
}
ABL_MAP = {"hurts": "important", "no_effect": "neutral", "improves": "noisy"}
df["abl_cat"] = df["abl_group"].map(ABL_MAP)

# ── Build 3x3 count matrix ────────────────────────────────────────────────────
matrix = pd.crosstab(df["shap_group"], df["abl_cat"])[ORDER].reindex(ORDER)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                         gridspec_kw={"width_ratios": [1.4, 1]})

# ── Left: 3x3 heatmap ─────────────────────────────────────────────────────────
ax = axes[0]
n_rows, n_cols = len(ORDER), len(ORDER)

for i, shap_cat in enumerate(ORDER):
    for j, abl_cat in enumerate(ORDER):
        count = int(matrix.loc[shap_cat, abl_cat])
        color = CELL_COLORS[(shap_cat, abl_cat)]

        rect = plt.Rectangle([j, n_rows - i - 1], 1, 1,
                              facecolor=color, edgecolor="white", linewidth=3)
        ax.add_patch(rect)

        # count (big)
        ax.text(j + 0.5, n_rows - i - 1 + 0.62, str(count),
                ha="center", va="center", fontsize=28, fontweight="bold",
                color="white")

        # feature names (small, up to 4)
        feats = df[(df["shap_group"] == shap_cat) & (df["abl_cat"] == abl_cat)]["feature_name"].tolist()
        preview = "\n".join(f"• {f[:28]}" for f in feats[:4])
        if len(feats) > 4:
            preview += f"\n  +{len(feats)-4} more"
        ax.text(j + 0.5, n_rows - i - 1 + 0.28, preview,
                ha="center", va="center", fontsize=5.5,
                color="white", alpha=0.92)

ax.set_xlim(0, n_cols)
ax.set_ylim(0, n_rows)
ax.set_xticks([0.5, 1.5, 2.5])
ax.set_xticklabels([LABELS[o] for o in ORDER], fontsize=11)
ax.set_yticks([0.5, 1.5, 2.5])
ax.set_yticklabels([LABELS[o] for o in reversed(ORDER)], fontsize=11)
ax.set_xlabel("Ablation says →", fontsize=12, labelpad=10)
ax.set_ylabel("← SHAP says", fontsize=12, labelpad=10)
ax.set_title("SHAP vs Ablation agreement matrix\n(each cell = feature count + examples)",
             fontsize=13, pad=14)
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)

# diagonal label
ax.text(1.5, -0.55, "◀ Diagonal = both methods agree ▶",
        ha="center", fontsize=10, color="#27ae60", fontweight="bold",
        transform=ax.transData)

legend_patches = [
    mpatches.Patch(color="#27ae60", label="Agreement"),
    mpatches.Patch(color="#f39c12", label="Mild disagreement"),
    mpatches.Patch(color="#e74c3c", label="Full contradiction"),
]
ax.legend(handles=legend_patches, loc="upper center",
          bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=9)

# ── Right: summary bar ────────────────────────────────────────────────────────
ax2 = axes[1]

agree    = sum(int(matrix.loc[c, c]) for c in ORDER)
mild     = sum(int(matrix.loc[r, c])
               for r in ORDER for c in ORDER
               if r != c and CELL_COLORS[(r,c)] == "#f39c12")
conflict = sum(int(matrix.loc[r, c])
               for r in ORDER for c in ORDER
               if CELL_COLORS[(r,c)] == "#e74c3c")

# agreement breakdown
agree_imp = int(matrix.loc["important", "important"])
agree_neu = int(matrix.loc["neutral",   "neutral"])
agree_noi = int(matrix.loc["noisy",     "noisy"])

categories = [
    f"Agree:\nImportant\n({agree_imp})",
    f"Agree:\nNeutral\n({agree_neu})",
    f"Agree:\nNoisy\n({agree_noi})",
    f"Mild\ndisagreement\n({mild})",
    f"Full\ncontradiction\n({conflict})",
]
values = [agree_imp, agree_neu, agree_noi, mild, conflict]
colors = ["#27ae60", "#2ecc71", "#1abc9c", "#f39c12", "#e74c3c"]

bars = ax2.barh(categories, values, color=colors, edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, values):
    ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
             str(val), va="center", fontsize=13, fontweight="bold")

ax2.set_xlim(0, max(values) * 1.25)
ax2.set_xlabel("Number of features", fontsize=11)
ax2.set_title(f"Summary: {agree} agree / {mild} mild disagreement / {conflict} contradiction",
              fontsize=11, pad=12)
ax2.invert_yaxis()
ax2.grid(axis="x", alpha=0.3)
for spine in ["top", "right"]:
    ax2.spines[spine].set_visible(False)

plt.suptitle("SHAP vs Ablation — Agreement & Contradiction Map (153 features)",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
out = OUT_DIR / "agreement_matrix.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
print(f"\nסיכום: {agree} הסכמות | {mild} אי-הסכמה קלה | {conflict} סתירות")
print(matrix)
