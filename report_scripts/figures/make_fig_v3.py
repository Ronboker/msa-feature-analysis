"""The final versions of two figures (report Figures 9 and 10), same style as make_figures.py:
  fig09_consistency_v3.png    the empirical "GUIDANCE" columns are the 2 FoldMason structure scores of Serok et al. 2026
  fig10_baliphy_steps_v3.png  Table 4, 10 paired seeds
Usage: python make_fig_v3.py   (writes the PNG files into the current folder)
"""
import numpy as np

from style import AL, BLUE, DARK, GREY, LIGHT, plt, save, use_report_style

use_report_style()
xs = np.arange(4)

fig, ax = plt.subplots(figsize=(8.5, 3.6))
G = {"Simulated: D → D + consistency": [.022, .021, -.006, .114],
     "Empirical: D without → with the 2 structure scores": [.085, .024, .182, .144],
     "Empirical: D → D + our consistency": [.020, .006, 0, .026]}
for k, (n, v) in enumerate(G.items()):
    ax.bar(xs + (k - 1) * .26, v, .26, color=[BLUE, DARK, GREY][k], label=n)
    for j, vv in enumerate(v):
        ax.text(xs[j] + (k - 1) * .26, vv + (.004 if vv >= 0 else -.012), f"{vv:+.3f}", ha="center", fontsize=7)
ax.axhline(0, color=DARK, lw=.8)
ax.set_xticks(xs)
ax.set_xticklabels(AL)
ax.set_ylabel("Change in within-aligner Spearman")
ax.legend(frameon=False, fontsize=8)
ax.set_title("New information adds the most where ranking was weakest (BAli-Phy)", loc="left")
save(fig, "fig09_consistency_v3.png")

st = [("SoP", .403), ("Model 1", .132), ("Model 2\n(original)", .501), ("Within-aligner\ntraining", .514),
      ("One model\nper aligner", .527), ("+ consistency", .663)]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.bar(range(len(st)), [v for _, v in st], color=[GREY, LIGHT, GREY, GREY, GREY, BLUE], width=.6)
for i, (_, v) in enumerate(st):
    ax.text(i, v + .015, f"{v:.3f}", ha="center", fontsize=9)
ax.set_xticks(range(len(st)))
ax.set_xticklabels([n for n, _ in st], fontsize=9)
ax.set_ylim(0, .78)
ax.set_ylabel("Within-BAli-Phy Spearman")
ax.set_title("Ranking inside BAli-Phy: from 0.50 to 0.66 (simulated data, 10 seeds)", loc="left")
save(fig, "fig10_baliphy_steps_v3.png")
