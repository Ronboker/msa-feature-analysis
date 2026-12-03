"""Figure 13 for all four aligners (Tal's comment): within-aligner Spearman, simulated data.
Values read from merge_feature/indel_experiment/results/: SoP aligner/sop_within_aligner_test.csv (10 seeds),
Model 1 aligner/aligner_summary.csv (Model 1, Model D, 5 seeds), Model 2 and steps 1-3 within_aligner/
  model_d_hist__model_d_wa_hist.txt, model_d_wa_hist__model_d_wa_ALonly_hist.txt,
  model_d_wa_ALonly_hist__model_d_cons_wa_ALonly_hist.txt (10 paired seeds; Model 1: 5 seeds).
Usage: python make_fig13_all_aligners.py
"""
from pathlib import Path

import pandas as pd

from style import AL, BLUE, GREY, LIGHT, plt, save, use_report_style

use_report_style()
steps = ["SoP", "Model 1", "Model 2\n(original)", "Within-aligner\ntraining", "One model\nper aligner", "+ consistency"]
IE = Path(__file__).resolve().parents[2] / "merge_feature" / "indel_experiment" / "results"
COLS = ["spearman_mafft", "spearman_prank", "spearman_muscle", "spearman_baliphy"]


def compare(name, which):
    """base or new column of a within_aligner_compare.py summary (10 paired seeds)"""
    rows = [l.split() for l in (IE / "within_aligner" / name).read_text().splitlines()]
    d = {r[0]: r for r in rows if r and r[0] in COLS}
    return [float(d[c][1 if which == "base" else 2]) for c in COLS]


sop = pd.read_csv(IE / "aligner" / "sop_within_aligner_test.csv").set_index("seed").loc["MEAN 10 seeds (Model 2)", COLS]
summ = pd.read_csv(IE / "aligner" / "aligner_summary.csv")
m1 = summ[(summ.config == "Model 1") & (summ.set == "Model D")].iloc[0][COLS]
V = {
    "SoP": list(sop.astype(float)),                                                   # 10 seeds
    "Model 1": list(m1.astype(float)),                                                # 5 seeds
    "Model 2": compare("model_d_hist__model_d_wa_hist.txt", "base"),
    "Within": compare("model_d_hist__model_d_wa_hist.txt", "new"),
    "Per aligner": compare("model_d_wa_hist__model_d_wa_ALonly_hist.txt", "new"),
    "Consistency": compare("model_d_wa_ALonly_hist__model_d_cons_wa_ALonly_hist.txt", "new"),
}
vals = list(V.values())
colors = [GREY, LIGHT, GREY, GREY, GREY, BLUE]
fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey=True)
for j, (ax, al) in enumerate(zip(axes.flat, AL)):
    v = [row[j] for row in vals]
    ax.bar(range(6), v, color=colors, width=.62)
    for i, x in enumerate(v):
        ax.text(i, x + .015, f"{x:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(6))
    ax.set_xticklabels(steps, fontsize=7.5)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"{al}: {v[2]:.2f} → {v[5]:.2f}", loc="left")
    if j % 2 == 0:
        ax.set_ylabel("Within-aligner Spearman")
fig.suptitle("Ranking within each aligner (simulated data, 10 seeds)", x=0.01, ha="left", fontweight="bold", fontsize=12)
save(fig, "fig13_all_aligners.png")
