"""
Learn a substitution matrix from the 210 amino-acid pair features with Ridge regression (report 4.3.1).

Question: if we let the data choose a score for every amino-acid pair (instead of BLOSUM62),
what scores come out, and how similar are they to BLOSUM62 / PAM250?
Data setup, demeaning and folds: ridge_common.py. alpha is chosen by 5-fold cross-validation over families.

Usage: python ridge_matrix.py [merged_features_ordered.csv]
Output (in the current folder): learned_matrix.csv, results.txt, heatmaps.png, scatter.png
"""
import sys
import time

import matplotlib
import numpy as np
import pandas as pd

from ridge_common import AAS, DEFAULT_SRC, PairData, ref_matrix, solve, to_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
OUT = "."
d = PairData(SRC)
col, aa_pairs, gap_pairs, extra = d.col, d.aa_pairs, d.gap_pairs, d.extra

alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10]
feat_sets = {
    "pairs (210 aa + 21 gap) + go/ge":                    aa_pairs + gap_pairs + extra,
    "BLOSUM62 SoP (match+mismatch) + gap pairs + go/ge":  ["sp_match_BLOSUM62", "sp_mismatch_BLOSUM62"] + gap_pairs + extra,
    "PAM250 SoP (match+mismatch) + gap pairs + go/ge":    ["sp_match_PAM250", "sp_mismatch_PAM250"] + gap_pairs + extra,
    "identity (same-aa / diff-aa only) + gap pairs + go/ge": ["same_aa", "diff_aa"] + gap_pairs + extra,
    "gap pairs + go/ge only (no substitution info)":      gap_pairs + extra,
}
lines, res = [], {}
for name, cols in feat_sets.items():
    a, r2, sp, XtX, Xty = d.cv_eval([col[c] for c in cols], alphas)
    res[name] = (a, XtX, Xty)
    s = f"{name:52s}  alpha={a:g}  CV R2={r2:.4f}  within-family Spearman={sp:.4f}"
    print(s, f"[{time.time() - d.t0:.0f}s]", flush=True)
    lines.append(s)

raw = -(d.M_all[:, col["sp_match_BLOSUM62"]] + d.M_all[:, col["sp_mismatch_BLOSUM62"]]).astype("float64")
s = f"{'raw BLOSUM62 SoP score alone (no fitting)':52s}  within-family Spearman={d.within_family_spearman(raw):.4f}"
print(s, flush=True)
lines.append(s)

# final fit of the pair model on all families -> learned matrix
cols = aa_pairs + gap_pairs + extra
best_a, XtX, Xty = res["pairs (210 aa + 21 gap) + go/ge"]
coef = pd.Series(solve(XtX.sum(0), Xty.sum(0), best_a), index=cols)
score = -coef  # dseq is a distance -> flip so that higher = better, like BLOSUM

L = to_matrix(score, aa_pairs)
L = L - np.nanmean(L.values)   # constant shift is unidentified (frequencies sum to 1) -> centre it
L.to_csv(f"{OUT}/learned_matrix.csv", float_format="%.4f")

iu = np.triu_indices(20)
B62, P250 = ref_matrix("BLOSUM62"), ref_matrix("PAM250")
lv = L.values[iu]
for nm, R in [("BLOSUM62", B62), ("PAM250", P250)]:
    rv = R.values[iu].astype(float)
    pr = np.corrcoef(lv, rv)[0, 1]
    sr = pd.Series(lv).corr(pd.Series(rv), method="spearman")
    s = f"learned matrix vs {nm}: Pearson={pr:.3f}  Spearman={sr:.3f}  (210 entries)"
    print(s, flush=True)
    lines.append(s)
diag, off = np.diag(L.values), L.values[np.triu_indices(20, 1)]
s = f"learned matrix: mean diagonal (same aa) = {diag.mean():.3f}, mean off-diagonal = {off.mean():.3f}"
print(s)
lines.append(s)

# bootstrap over families for stability of the correlation with BLOSUM62
rng = np.random.default_rng(0)
boots = []
n_fam = len(d.fam_slices)
for b in range(50):
    cnt = np.bincount(rng.integers(0, n_fam, n_fam), minlength=n_fam)
    cb = pd.Series(-solve(np.tensordot(cnt, XtX, 1), cnt @ Xty, best_a), index=cols)
    boots.append(np.corrcoef(to_matrix(cb, aa_pairs).values[iu], B62.values[iu].astype(float))[0, 1])
s = (f"bootstrap (50x over families) Pearson vs BLOSUM62: mean={np.mean(boots):.3f}  "
     f"2.5-97.5%=[{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}]")
print(s)
lines.append(s)
s = "gap-pair scores (higher = better): " + ", ".join(f"{c}={score[c]:.2f}" for c in sorted(gap_pairs, key=lambda c: -score[c]))
lines.append(s)
s = f"go/ge scores (higher = better): sp_go={score['sp_go']:.3f}, sp_ge={score['sp_ge']:.3f}"
print(s)
lines.append(s)
open(f"{OUT}/results.txt", "w").write("\n".join(lines) + "\n")

# figures
fig, ax = plt.subplots(1, 2, figsize=(14, 6.2))
for a_, M, t in [(ax[0], L, "Learned from data (Ridge, higher = better)"), (ax[1], B62, "BLOSUM62")]:
    v = np.nanmax(np.abs(M.values))
    im = a_.imshow(M.values.astype(float), cmap="RdBu", vmin=-v, vmax=v)
    a_.set_xticks(range(20), AAS)
    a_.set_yticks(range(20), AAS)
    a_.set_title(t)
    for k in [5, 9, 12, 16, 19]:   # lines between the Dayhoff groups
        a_.axhline(k - .5, color="k", lw=.6)
        a_.axvline(k - .5, color="k", lw=.6)
    fig.colorbar(im, ax=a_, shrink=.8)
fig.suptitle("Substitution scores: learned vs BLOSUM62 (amino acids ordered by Dayhoff groups)")
fig.tight_layout()
fig.savefig(f"{OUT}/heatmaps.png", dpi=150)

fig, a_ = plt.subplots(figsize=(6, 5.5))
rv = B62.values[iu].astype(float)
isd = iu[0] == iu[1]
a_.scatter(rv[~isd], lv[~isd], s=14, alpha=.6, label="different aa")
a_.scatter(rv[isd], lv[isd], s=30, c="crimson", label="same aa (diagonal)")
a_.set_xlabel("BLOSUM62 score")
a_.set_ylabel("learned score")
a_.set_title(f"Learned vs BLOSUM62 (Pearson {np.corrcoef(lv, rv)[0, 1]:.2f})")
a_.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/scatter.png", dpi=150)
print(f"done in {time.time() - d.t0:.0f}s")
