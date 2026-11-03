"""Figures 1-12 of the report draft, from the saved results (no training).

Figures 1, 2, 3, 5, 6 and 7 read result files; the bar values of figures 4 and 8-12 are the numbers of the
report tables, typed in here.
Usage: python make_figures.py   (writes the PNG files into the current folder)
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

from style import (AL, BLUE, CLUSTER_CHECK, DARK, FEATURE_IMPORTANCE, GREY, IE_RESULTS, LIGHT, SBFE, THE_DATA,
                   plt, save, use_report_style)

use_report_style()

# ---- Figures 1 + 2: correlation heatmap and dendrogram (simulated, within families = Model 2 view)
C = pd.read_csv(CLUSTER_CHECK / "corr_orthomam_opt2_withinfamily_model2.csv", index_col=0)
D = np.clip(1 - C.abs().values, 0, 1)
np.fill_diagonal(D, 0)
D = (D + D.T) / 2
Z = linkage(squareform(D, checks=False), "average")
order = dendrogram(Z, no_plot=True)["leaves"]
Co = C.values[np.ix_(order, order)]
fig, ax = plt.subplots(figsize=(7.2, 6.4))
im = ax.imshow(Co, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
ax.set_xticks([])
ax.set_yticks([])
cl = pd.read_csv(CLUSTER_CHECK / "clusters_orthomam_opt2_withinfamily_model2.csv", index_col=0)["cluster"]
cl = cl.reindex(C.index[order]).values
start = 0
for i in range(1, len(cl) + 1):           # a box around every cluster of 4 or more features
    if i == len(cl) or cl[i] != cl[start]:
        if i - start >= 4:
            ax.add_patch(plt.Rectangle((start - .5, start - .5), i - start, i - start, fill=False, ec="black", lw=1.1))
            names = list(C.index[order][start:i])
            sop = sum(n.startswith("sp_") for n in names)
            ax.text(i + 1, (start + i) / 2, f"{i-start} features ({sop} SoP)", va="center", fontsize=8, color=DARK)
        start = i
ax.set_title("Most SoP features are near copies of each other\nWithin-family Pearson correlation of the 150 features, "
             "simulated data (ordered by cluster)", loc="left", fontsize=10)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.28)
cb.set_label("Pearson r")
save(fig, "fig01_correlation_heatmap.png")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
dendrogram(Z, ax=a1, no_labels=True, color_threshold=0.3, above_threshold_color=GREY)
a1.axhline(0.3, color=BLUE, ls="--", lw=1.2)
a1.text(5, 0.32, "cut at distance 0.3  (|r| > 0.7)", color=BLUE, fontsize=9)
a1.set_ylabel("Distance  1 − |r|")
a1.set_title("a. Dendrogram, simulated data, within families (41 clusters)", loc="left")
rows = [("Simulated, all MSAs\n(Model 1 view)", 30), ("Simulated, within families\n(Model 2 view)", 41),
        ("Empirical, all MSAs\n(Model 1 view)", 31), ("Empirical, within families\n(Model 2 view)", 38)]
y = np.arange(len(rows))[::-1]
a2.barh(y, [r[1] for r in rows], color=[GREY, BLUE, GREY, BLUE], height=.6)
for yi, r in zip(y, rows):
    a2.text(r[1] + .6, yi, str(r[1]), va="center", fontsize=9)
a2.set_yticks(y)
a2.set_yticklabels([r[0] for r in rows], fontsize=8)
a2.set_xlim(0, 48)
a2.set_xticks([])
a2.set_title("b. Number of clusters", loc="left")
a2.spines["bottom"].set_visible(False)
save(fig, "fig02_dendrogram_clusters.png")

# ---- Figure 3: d_seq per aligner
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, ds, ttl in [(axs[0], "orthomam", "a. Simulated (OrthoMaM)"), (axs[1], "balibase", "b. Empirical (BAliBASE)")]:
    x = pd.read_csv(THE_DATA / f"{ds}_features_w_aligner_090426.csv", usecols=["aligner", "dseq_from_true"])
    data = [x.loc[x.aligner == a, "dseq_from_true"].values for a in ["mafft", "prank", "muscle", "baliphy"]]
    med = [np.median(d) for d in data]
    best = int(np.argmin(med))
    bp = ax.boxplot(data, showfliers=False, widths=.55, patch_artist=True, medianprops={"color": "black"})
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor(BLUE if i == best else LIGHT)
        b.set_edgecolor(DARK)
    for i, m in enumerate(med):
        ax.text(i + 1.32, m, f"{m:.3f}", va="center", fontsize=8)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(AL)
    ax.set_ylabel("d_seq (lower = more accurate)")
    ax.set_title(ttl, loc="left")
fig.suptitle("The aligner sets the level of accuracy: BAli-Phy is best on simulated data, Muscle on empirical data",
             x=0.01, ha="left", fontweight="bold", fontsize=11)
save(fig, "fig03_dseq_by_aligner.png")

# ---- Figure 4: eta^2 and within-aligner Spearman (values from aligner_analysis.py and the within-aligner tables)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 2]})
lab = ["True accuracy\n(d_seq)", "Model 1\npredictions", "Model 2\npredictions"]
val = [0.54, 0.395, 0.82]
err = [0, 0.045, 0.01]
a1.bar(lab, val, yerr=err, color=[GREY, LIGHT, BLUE], capsize=4, width=.6)
for i, v in enumerate(val):
    a1.text(i, v + .05, f"{v:.2f}" if i != 1 else "0.35–0.44", ha="center", fontsize=9)
a1.set_ylim(0, 1)
a1.set_ylabel("Share of within-family variance\nexplained by the aligner (η²)")
a1.set_title("a. Model 2 separates aligners\nmore than the truth does", loc="left")
M = {"SoP": [.682, .875, .586, .403], "Model 1": [.638, .831, .334, .132], "Model 2": [.885, .918, .783, .489],
     "Ridge per aligner": [.905, .939, .818, .533]}
cols = {"SoP": GREY, "Model 1": LIGHT, "Model 2": BLUE, "Ridge per aligner": DARK}
w = .2
xs = np.arange(4)
for k, (n, v) in enumerate(M.items()):
    a2.bar(xs + (k - 1.5) * w, v, w, color=cols[n], label=n)
a2.set_xticks(xs)
a2.set_xticklabels(AL)
a2.set_ylim(0, 1)
a2.set_ylabel("Within-aligner Spearman with d_seq")
a2.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.13))
a2.set_title("b. Ranking inside each aligner is weak, worst in BAli-Phy", loc="left", pad=22)
save(fig, "fig04_aligner_eta_within.png")

# ---- Figure 5: sign flips (within_aligner_features.py)
s = pd.read_csv(IE_RESULTS / "within_aligner_features" / "sign_flip_features.csv")
s = s.sort_values("range", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(6.6, 5.6))
im = ax.imshow(s[["mafft", "prank", "muscle", "baliphy"]].values, cmap="RdBu_r", vmin=-.9, vmax=.9, aspect="auto")
for i in range(len(s)):
    for j, c in enumerate(["mafft", "prank", "muscle", "baliphy"]):
        v = s.iloc[i][c]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(v) > .55 else "black")
ax.set_xticks(range(4))
ax.set_xticklabels(AL)
ax.set_yticks(range(len(s)))
ax.set_yticklabels(s.feature, fontsize=7.5)
ax.set_title("The same feature means opposite things in different aligners\nSpearman of each feature with d_seq "
             "inside each aligner (15 largest sign changes)", loc="left", fontsize=10)
cb = fig.colorbar(im, ax=ax, fraction=.04)
cb.set_label("Spearman ρ with d_seq (+ = higher value, worse MSA)")
save(fig, "fig05_sign_flips.png")

# ---- Figure 6: feature importance of the pre-trained model (analysis/01_eda_overlap_aligner)
u = pd.read_csv(FEATURE_IMPORTANCE / "unified_scores.csv").sort_values("unified_score", ascending=False).head(20)[::-1]
fig, ax = plt.subplots(figsize=(7, 5.4))
c = [BLUE if a == "consensus_important" else GREY for a in u.agreement]
ax.barh(u.feature_name, u.unified_score, color=c, height=.65)
ax.set_xlabel("Combined importance (ablation + SHAP + bootstrap, percentile scale)")
ax.tick_params(axis="y", labelsize=7.5)
ax.set_title("The pre-trained model relies mostly on match, mismatch and gap-column features\nTop 20 features "
             "(blue = both methods agree the feature is important)", loc="left", fontsize=10)
save(fig, "fig06_feature_importance.png")

# ---- Figure 7: backward elimination curves (sequential_elimination_full.py)
fig, ax = plt.subplots(figsize=(8, 3.8))
for ds, col, lbl in [("ORTHOMAM_MODEL2", BLUE, "Simulated"), ("BALIBASE_MODEL2", DARK, "Empirical")]:
    h = pd.read_csv(SBFE / ds / "sbfe_full_history.csv")
    ax.plot(h.n_features, h.metric, color=col, lw=1.4, label=lbl)
    b = h.loc[h.metric.idxmax()]
    ax.plot(b.n_features, b.metric, "o", color=col)
    ax.annotate(f"best: {int(b.n_features)} features ({b.metric:.3f})", (b.n_features, b.metric), xytext=(8, 8),
                textcoords="offset points", fontsize=8, color=col)
    full = h.iloc[0]
    ax.axhline(full.metric, color=col, ls=":", lw=.8)
ax.invert_xaxis()
ax.set_xlabel("Number of features left (features removed one by one →)")
ax.set_ylabel("Within-family Spearman (test)")
ax.set_ylim(.87, .96)
ax.legend(frameon=False)
ax.text(150, .872, "dotted lines = all features", fontsize=8, color=GREY)
ax.set_title("Accuracy holds down to about 20 features (Model 2, backward elimination with retraining)", loc="left")
save(fig, "fig07_sbfe_curve.png")

# ---- Figure 8: Ridge + LASSO (values from analysis/03_linear_models/results.txt, aa_groups_results.txt, lasso_results.txt)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
r = [("Learned 210 pairs", .8609), ("BLOSUM62", .8623), ("PAM250", .8624), ("Dayhoff 6 groups", .8573),
     ("Hydrophobic / polar", .8566), ("3 charge classes", .8547), ("Identical / different", .8484),
     ("No substitution info", .7953)]
yy = np.arange(len(r))[::-1]
a1.barh(yy, [v for _, v in r], color=[BLUE] + [GREY] * 6 + [LIGHT], height=.6)
for yi, (_, v) in zip(yy, r):
    a1.text(v + .002, yi, f"{v:.3f}", va="center", fontsize=8)
a1.set_yticks(yy)
a1.set_yticklabels([n for n, _ in r], fontsize=8)
a1.set_xlim(.75, .89)
a1.set_xlabel("Within-family Spearman (5-fold family CV)")
a1.set_title("a. Ridge: almost any substitution\ndescription is as good as BLOSUM62", loc="left")
p = [(1, .7223), (5, .8256), (9, .8446), (19, .8509), (23, .8529), (29, .8532), (32, .8529), (36, .8525),
     (45, .8531), (50, .8550), (54, .8554), (62, .8570), (69, .8594), (72, .8612), (88, .8618), (103, .8618),
     (118, .8611), (146, .8599), (159, .8585), (173, .8570), (188, .8558), (201, .8545), (214, .8535), (227, .8510)]
a2.plot([a for a, _ in p], [b for _, b in p], color=DARK, lw=1.3, marker="o", ms=3)
a2.plot(72, .8612, "o", color=BLUE, ms=7)
a2.annotate("72 of 233 features: 0.861", (72, .8612), xytext=(10, -22), textcoords="offset points", color=BLUE, fontsize=8)
a2.set_xlabel("Non-zero features in the LASSO model (of 233)")
a2.set_ylabel("Within-family Spearman")
a2.set_ylim(.70, .875)
a2.set_title("b. LASSO path: 72 features reach full accuracy", loc="left")
save(fig, "fig08_ridge_lasso.png")

# ---- Figure 9: feature-set comparisons (Table 3)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
# (label, difference, 95% CI low, high)
sim = [("E vs D\n(12 → 231 pairs)", -.0004, -.0014, .0005),
       ("E-LearnedSoP vs D\n(12 → 1 learned score)", -.0027, -.0036, -.0018),
       ("E − 4 vs E\n(4 gap-only SoP removed)", -.0029, None, None),
       ("A vs D\n(only 4 gap-only SoP kept)", -.0125, None, None)]
yy = np.arange(len(sim))[::-1]
for yi, (n, v, lo, hi) in zip(yy, sim):
    a1.plot([0, v], [yi, yi], color=LIGHT, lw=3)
    a1.plot(v, yi, "o", color=BLUE if abs(v) < .001 else DARK)
    if lo is not None:
        a1.plot([lo, hi], [yi, yi], color=BLUE if abs(v) < .001 else DARK, lw=1)
    a1.text(v - .0006, yi + .22, f"{v:+.4f}", fontsize=8, ha="right" if v < -.001 else "left")
a1.axvline(0, color=DARK, lw=.8)
a1.set_yticks(yy)
a1.set_yticklabels([s[0] for s in sim], fontsize=8)
a1.set_xticks([-0.012, -0.008, -0.004, 0])
a1.set_xlim(-0.0145, 0.002)
a1.set_xlabel("Difference in within-family Pearson")
a1.set_title("a. Simulated: the pairs replace the 12,\nnot the SoP with gap costs", loc="left")
# (label, difference in success rate, significant)
emp = [("D − 12 vs D", .5, False), ("E vs D", -1.9, False), ("E − 4 vs E", 1.2, False), ("Merged vs D", -2.0, False),
       ("A vs D", -4.2, True), ("B vs A (210 aa pairs removed)", 4.9, True), ("C vs A", .8, False)]
yy = np.arange(len(emp))[::-1]
a2.barh(yy, [e[1] for e in emp], color=[(BLUE if e[1] > 0 else DARK) if e[2] else LIGHT for e in emp], height=.6)
for yi, e in zip(yy, emp):
    a2.text(e[1] + (.2 if e[1] >= 0 else -.2), yi, f"{e[1]:+.1f}", va="center", ha="left" if e[1] >= 0 else "right",
            fontsize=8)
a2.axvline(0, color=DARK, lw=.8)
a2.set_yticks(yy)
a2.set_yticklabels([e[0] for e in emp], fontsize=8)
a2.set_xlim(-6.5, 7)
a2.set_xlabel("Difference in 'closer than SoP' (percentage points)")
a2.set_title("b. Empirical: the 210 amino-acid pairs hurt\n(dark = significant)", loc="left")
save(fig, "fig09_feature_sets.png")

# ---- Figure 10: consistency (older version; the report uses fig09_consistency_v3.png from make_fig_v3.py)
fig, ax = plt.subplots(figsize=(8.5, 3.6))
G = {"Simulated: D → D + consistency": [.022, .021, -.006, .114],
     "Empirical: D without → with GUIDANCE": [.085, .024, .182, .144],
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
ax.set_title("Consistency adds the most where ranking was weakest (BAli-Phy)", loc="left")
save(fig, "fig10_consistency.png")

# ---- Figure 11: BAli-Phy progression (older version; the report uses fig10_baliphy_steps_v3.png)
st = [("SoP", .403), ("Model 1", .132), ("Model 2\n(original)", .489), ("Within-aligner\ntraining", .517),
      ("One model\nper aligner", .528), ("+ consistency", .667)]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.bar(range(len(st)), [v for _, v in st], color=[GREY, LIGHT, GREY, GREY, GREY, BLUE], width=.6)
for i, (_, v) in enumerate(st):
    ax.text(i, v + .015, f"{v:.3f}", ha="center", fontsize=9)
ax.set_xticks(range(len(st)))
ax.set_xticklabels([n for n, _ in st], fontsize=9)
ax.set_ylim(0, .78)
ax.set_ylabel("Within-BAli-Phy Spearman")
ax.set_title("Ranking inside BAli-Phy: from 0.49 to 0.67 (simulated data)", loc="left")
save(fig, "fig11_baliphy_steps.png")

# ---- Figure 12: the two-stage pipeline (Table 5)
fig = plt.figure(figsize=(10, 4.6))
g = fig.add_gridspec(2, 1, height_ratios=[1, 1.4])
a0 = fig.add_subplot(g[0])
a0.axis("off")
a0.set_xlim(0, 10)
a0.set_ylim(0, 1.6)
boxes = [(0.1, "1,600 alternative\nMSAs of a family"), (2.6, "Stage 1: normal Model 2\nscores all 1,600"),
         (5.1, "Take the aligner of\nits top MSA"), (7.6, "Stage 2: within-aligner\nmodel ranks ~400 MSAs")]
for x0, t in boxes:
    a0.add_patch(plt.Rectangle((x0, .45), 2.2, .9, fc=LIGHT if x0 < 7 else BLUE, ec=DARK, alpha=.9))
    a0.text(x0 + 1.1, .9, t, ha="center", va="center", fontsize=8.5, color="white" if x0 > 7 else "black")
for x0 in [2.3, 4.8, 7.3]:
    a0.annotate("", (x0 + .3, .9), (x0, .9), arrowprops={"arrowstyle": "->", "color": DARK})
a0.text(8.7, .2, "→ the chosen MSA", ha="center", fontsize=8.5)
a0.set_title("a. The two-stage pipeline", loc="left")
a1 = fig.add_subplot(g[1])
# (label, chosen d_seq of Model 2, of the pipeline, best possible, significant)
rows = [("Simulated, D", .0320, .0314, .0267, True), ("Simulated, E", .0320, .0312, .0267, True),
        ("Empirical, D", .1986, .1974, .1789, False), ("Empirical, E", .2005, .1974, .1789, True)]
yy = np.arange(len(rows))[::-1]
for yi, (n, a, b, best, sig) in zip(yy, rows):
    ga, gb = (a - best) / (a - best) * 100, (b - best) / (a - best) * 100
    a1.barh(yi + .17, ga, .32, color=GREY)
    a1.barh(yi - .17, gb, .32, color=BLUE if sig else LIGHT)
    a1.text(gb + 1, yi - .17, f"{100-gb:.0f}% of the gap closed{'' if sig else ' (n.s.)'}", va="center", fontsize=8)
a1.set_yticks(yy)
a1.set_yticklabels([r[0] for r in rows], fontsize=9)
a1.set_xlim(0, 130)
a1.set_xlabel("Distance of the chosen MSA above the best possible (normal Model 2 = 100%)")
a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
          labels=["Normal Model 2", "Two-stage pipeline"], frameon=False, fontsize=8, loc="lower right")
a1.set_title("b. The pipeline chooses MSAs closer to the best one", loc="left")
save(fig, "fig12_pipeline.png")
