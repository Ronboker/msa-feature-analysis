"""Figure 4a and 4b of the report (Table 3): head-to-head comparisons of the feature sets.

For 'X vs Y', on the same test MSA-batches of the 10 paired seeds (saved per-batch picks): % of MSA-batches in which
X picked the MSA closer to the true alignment (lower dseq), both picked the same MSA, or Y picked the closer one, mean
over seeds (= the X closer / Ties / Y closer columns of Table 3). Right of each bar: who is better when the difference
(X closer - Y closer) has a 95% t-interval over seeds without 0 (P < 0.05), with P and the Benjamini-Hochberg q of
Table 3 (q over its 24 head-to-head comparisons, from ../pvalues/head2head_table3.csv); else 'no difference'.
  fig09_feature_sets.png      every feature set against D (which one can replace D?), a. simulated, b. empirical;
  fig09b_empirical_gaps.png   empirical, step by step: gaps + 210 aa pairs (A) vs D, removing the 210 (B vs A),
                              gaps only (B, C_gap21) vs D.
Reads: merge_feature/indel_experiment/results/paper_metrics/per_batch_<tag>_seed<s>.csv, ../pvalues/head2head_table3.csv
Writes (current folder): the two PNG files and fig09_feature_sets_values.csv
Usage: python make_fig09_feature_sets.py
"""
import glob
import re

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats

from style import DARK, GREY, HERE, IE_RESULTS, LIGHT, plt, save, use_report_style

use_report_style()
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.it": "DejaVu Sans:italic", "mathtext.rm": "DejaVu Sans",
                     "mathtext.bf": "DejaVu Sans:bold"})
PM = IE_RESULTS / "paper_metrics"
Q = pd.read_csv(HERE.parent / "pvalues" / "head2head_table3.csv").set_index(["base", "new"])["q_BH_24"]
GREEN, RED = "#2E7D5B", "#B03A2E"


def it(name):
    """a model name in italics ('-' kept upright, '_' literal)"""
    return "-".join(r"$\mathit{" + p.replace("_", r"\_") + "}$" for p in name.split("-"))


def per_seed(base, new):
    """per seed (X = new, Y = base): % X closer, % Y closer, and the difference in success rate (closer than SoP)"""
    def files(tag):
        return {re.search(r"_seed(\d+)\.csv$", f).group(1): f for f in glob.glob(str(PM / f"per_batch_{tag}_seed*.csv"))}
    fb, fn = files(base), files(new)
    xw, yw, succ = [], [], []
    for s in sorted(set(fb) & set(fn), key=int):
        cols = ["code1", "pick_dseq", "sop_pick_dseq"]
        m = pd.read_csv(fb[s])[cols].merge(pd.read_csv(fn[s])[cols], on="code1", suffixes=("_y", "_x"))
        xw.append(100 * (m.pick_dseq_x < m.pick_dseq_y).mean())
        yw.append(100 * (m.pick_dseq_x > m.pick_dseq_y).mean())
        succ.append(100 * ((m.pick_dseq_x < m.sop_pick_dseq_x).mean() - (m.pick_dseq_y < m.sop_pick_dseq_y).mean()))
    return np.array(xw), np.array(yw), np.array(succ)


def panel(ax, rows, title, tag):
    """rows: (X name, Y name, description, Y tag, X tag); one stacked bar per row"""
    yy = np.arange(len(rows))[::-1]
    out = []
    for yi, (xn, yn, desc, base, new) in zip(yy, rows):
        xw, yw, succ = per_seed(base, new)
        x, y = xw.mean(), yw.mean()
        t = 100 - x - y
        for left, w, c, tc in [(0, x, GREEN, "white"), (x, t, LIGHT, DARK), (x + t, y, RED, "white")]:
            ax.barh(yi, w, left=left, color=c, height=.62)
            ax.text(left + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=8, color=tc)
        d = xw - yw
        half = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        p = stats.ttest_1samp(d, 0).pvalue
        q = Q.get((base, new), np.nan)
        if d.mean() - half > 0 or d.mean() + half < 0:
            win = xn if d.mean() > 0 else yn
            txt, col = f"{it(win)} better\nP = {p:.3f}, q = {q:.3f}", GREEN if d.mean() > 0 else RED
        else:
            txt, col = f"no difference\nP = {p:.2f}", GREY
        ax.text(102, yi, txt, va="center", fontsize=7.5, color=col)
        out.append(dict(figure=tag, comparison=f"{xn} vs {yn}", X=new, Y=base, x_closer=x, same=t, y_closer=y,
                        diff=d.mean(), ci_lo=d.mean() - half, ci_hi=d.mean() + half, P=p, q_table3=q,
                        success_diff=succ.mean()))
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{it(xn)} vs {it(yn)}" + (f"\n({desc})" if desc else "") for xn, yn, desc, _, _ in rows],
                       fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of test MSA-batches")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left")
    return out


def legend(fig, y):
    fig.legend(handles=[Patch(color=GREEN, label="first model picked the MSA closer to the true alignment"),
                        Patch(color=LIGHT, label="both picked the same MSA"),
                        Patch(color=RED, label="second model picked the MSA closer to the true alignment")],
               loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.5, y))


# ---- Figure 9: every feature set against D (only comparisons of Table 3, so each has its q)
SIM = [("D-noSubSoP", "D", "12 substitution SoP removed", "model_d", "model_d_nosubst"),
       ("E", "D", "12 substitution SoP → 231 pair counts", "model_d", "model_d_subst2pairs"),
       ("E-LearnedSoP", "D", "12 substitution SoP → 1 learned score", "model_d_hist", "model_e_learned_hist"),
       ("A", "D", "only the 4 gap-only SoP + 231 pair counts", "model_d", "model_a")]
EMP = [("D-noSubSoP", "D", "12 substitution SoP removed", "balibase_d_hist", "balibase_d_m12_hist"),
       ("E", "D", "12 substitution SoP → 231 pair counts", "balibase_d_hist", "balibase_e_hist"),
       ("A", "D", "only the 4 gap-only SoP + 231 pair counts", "balibase_d_hist", "balibase_a_hist"),
       ("B", "D", "gaps only: 4 gap-only SoP + 21 gap pairs", "balibase_d_hist", "balibase_b_hist"),
       ("E_gap21", "D", "12 substitution SoP → 21 gap pairs", "balibase_d_hist", "balibase_e_gap21_hist"),
       ("C_gap21", "D", "no SoP at all, 21 gap pairs", "balibase_d_hist", "balibase_c_gap21_hist")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"wspace": 1.0})
out = panel(a1, SIM, "Simulated data", "fig09")
out += panel(a2, EMP, "Empirical data", "fig09")
legend(fig, -.06)
fig.text(.005, .97, "a", fontsize=16, fontweight="bold", va="top")   # Figure 4a of the report
save(fig, "fig09_feature_sets.png")

# ---- Figure 9b: empirical, step by step
CHAIN = [("A", "D", "1. gaps + the 210 amino-acid pairs", "balibase_d_hist", "balibase_a_hist"),
         ("B", "A", "2. the 210 amino-acid pairs removed", "balibase_a_hist", "balibase_b_hist"),
         ("B", "D", "3. gaps only (4 gap-only SoP + 21 gap pairs)", "balibase_d_hist", "balibase_b_hist"),
         ("C_gap21", "D", "4. gaps only, no SoP at all (21 gap pairs)", "balibase_d_hist", "balibase_c_gap21_hist")]
fig, ax = plt.subplots(figsize=(8.5, 3.9))
out += panel(ax, CHAIN, "Empirical data, step by step", "fig09b")
fig.text(.005, .97, "b", fontsize=16, fontweight="bold", va="top")   # Figure 4b of the report
legend(fig, -.1)
save(fig, "fig09b_empirical_gaps.png")
pd.DataFrame(out).round(4).to_csv("fig09_feature_sets_values.csv", index=False)
