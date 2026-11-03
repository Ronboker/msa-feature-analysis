"""
LASSO instead of Ridge on the same pair features (report 4.3.2): how many of the 233 inputs are really needed?

Same data, demeaning and 5 family folds as ridge_matrix.py (ridge_common.py). LASSO is solved by coordinate
descent on the Gram matrix X'X (standardized features, so rare pairs get a fair penalty), along a path of
30 penalties from lambda_max down to 1e-4 * lambda_max.
Needs learned_matrix.csv from ridge_matrix.py in the current folder (for the Ridge vs LASSO comparison).

Usage: python lasso_matrix.py [merged_features_ordered.csv]
Output (in the current folder): lasso_results.txt, lasso_matrix.csv, lasso_path.png, lasso_vs_ridge.png
"""
import sys
import time

import matplotlib
import numpy as np
import pandas as pd

from ridge_common import AAS, DEFAULT_SRC, PairData, ref_matrix, to_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
d = PairData(SRC)
col, aa_pairs, gap_pairs, extra = d.col, d.aa_pairs, d.gap_pairs, d.extra
y, fam_slices, fold_of_fam = d.y, d.fam_slices, d.fold_of_fam

cols = aa_pairs + gap_pairs + extra
idx = [col[c] for c in cols]
XtX, Xty = d.fam_stats(idx)
N = len(y)
G_all, b_all = XtX.sum(0), Xty.sum(0)
scale = np.sqrt(np.diag(G_all) / N)            # std of each (demeaned) feature -> fair penalty for rare pairs


def lasso_cd(G, b, n, lam, w0=None, iters=500, tol=1e-7):
    """min (1/2n)||y - Xw||^2 + lam*||w||_1, using only G = X'X, b = X'y (standardized space)."""
    A, c = G / n, b / n
    w = np.zeros(len(c)) if w0 is None else w0.copy()
    r = c - A @ w
    diag = np.diag(A)
    for _ in range(iters):
        maxd = 0.0
        for j in range(len(c)):
            wj = w[j]
            rho = r[j] + diag[j] * wj
            new = np.sign(rho) * max(abs(rho) - lam, 0.0) / diag[j]
            if new != wj:
                r -= A[:, j] * (new - wj)
                w[j] = new
                maxd = max(maxd, abs(new - wj))
        if maxd < tol:
            break
    return w


def std(G, b):
    """move X'X and X'y to standardized coordinates"""
    return G / np.outer(scale, scale), b / scale


Gs, bs = std(G_all, b_all)
lam_max = np.abs(bs).max() / N
lams = lam_max * np.logspace(0, -4, 30)[1:]

# CV along the path (5 folds by family, same folds as Ridge); warm start from the previous lambda
path_sp, path_r2 = [], []
preds = np.zeros((len(lams), N))
for k in range(5):
    tr = fold_of_fam != k
    Gk, bk = std(XtX[tr].sum(0), Xty[tr].sum(0))
    nk = sum(fam_slices[f].stop - fam_slices[f].start for f in np.where(tr)[0])
    w = None
    for li, lam in enumerate(lams):
        w = lasso_cd(Gk, bk, nk, lam, w)
        beta = w / scale
        for f in np.where(~tr)[0]:
            s = fam_slices[f]
            preds[li, s] = d.M_all[s][:, idx].astype("float64") @ beta
for li, lam in enumerate(lams):
    p = preds[li]
    path_r2.append(d.r2(p))
    path_sp.append(d.within_family_spearman(p))

# full-data path: number of non-zero pairs + order in which pairs enter
w = None
full_w = []
for lam in lams:
    w = lasso_cd(Gs, bs, N, lam, w)
    full_w.append(w.copy())
full_w = np.array(full_w)
path_nz = (full_w != 0).sum(1)
best = int(np.argmax(path_r2))
# sparsest model within 0.002 Spearman of the best
within = [i for i in range(len(lams)) if path_sp[i] >= max(path_sp) - 0.002]
sparse = min(within, key=lambda i: path_nz[i])

lines = []


def out(s):
    print(s, flush=True)
    lines.append(s)


out("LASSO path (lambda / lambda_max, non-zero features of 233, CV R2, within-family Spearman):")
for i, lam in enumerate(lams):
    tag = "  <- best CV R2" if i == best else ("  <- sparsest within 0.002 Spearman of best" if i == sparse else "")
    out(f"  {lam / lam_max:9.2e}  nz={path_nz[i]:3d}  R2={path_r2[i]:.4f}  Spearman={path_sp[i]:.4f}{tag}")

iu = np.triu_indices(20)
B62, P250 = ref_matrix("BLOSUM62"), ref_matrix("PAM250")
ridge = pd.read_csv("learned_matrix.csv", index_col=0)


def summarize(i, label):
    beta = pd.Series(-full_w[i] / scale, index=cols)        # flip sign: higher = better
    L = to_matrix(beta, aa_pairs)
    nz_aa = int((beta[aa_pairs] != 0).sum())
    lv = L.values[iu]
    out(f"\n[{label}] lambda/lambda_max={lams[i] / lam_max:.2e}: {path_nz[i]} non-zero of 233 ({nz_aa} of 210 aa pairs), "
        f"CV Spearman={path_sp[i]:.4f}, CV R2={path_r2[i]:.4f}")
    for nm, R in [("BLOSUM62", B62), ("PAM250", P250)]:
        out(f"  vs {nm}: Pearson={np.corrcoef(lv, R.values[iu].astype(float))[0, 1]:.3f}")
    out(f"  vs Ridge matrix: Pearson={np.corrcoef(lv, ridge.values[iu])[0, 1]:.3f}")
    dg = np.diag(L.values)
    off = L.values[np.triu_indices(20, 1)]
    out(f"  diagonal kept {int((dg != 0).sum())}/20 (mean {dg.mean():.2f}); "
        f"off-diagonal kept {int((off != 0).sum())}/190 (mean {off.mean():.2f})")
    top = beta[aa_pairs][beta[aa_pairs] != 0].sort_values()
    out("  most positive aa pairs: " + ", ".join(f"{c.upper()}={v:.1f}" for c, v in top[::-1][:10].items()))
    out("  most negative aa pairs: " + ", ".join(f"{c.upper()}={v:.1f}" for c, v in top[:8].items()))
    out(f"  gap open/extend: sp_go={beta['sp_go']:.2f}  sp_ge={beta['sp_ge']:.2f}")
    return L


L_best = summarize(best, "best CV")
L_sparse = summarize(sparse, "sparse")
L_sparse.to_csv("lasso_matrix.csv", float_format="%.4f")

# entry order along the path (first 25 features to become non-zero)
first = {}
for i in range(len(lams)):
    for j in np.where(full_w[i] != 0)[0]:
        first.setdefault(cols[j], i)
order = sorted(first, key=lambda c: (first[c], -abs(full_w[first[c], cols.index(c)])))
out("\nfirst 25 features to enter the LASSO path: " + ", ".join(c.upper() for c in order[:25]))
open("lasso_results.txt", "w").write("\n".join(lines) + "\n")

# figures (the two reference lines are the Ridge results from results.txt)
fig, ax1 = plt.subplots(figsize=(8, 4.5))
ax1.plot(path_nz, path_sp, "o-", color="#2a6fdb")
ax1.axhline(0.8609, color="grey", ls="--", lw=1)
ax1.text(path_nz.max(), 0.8612, "Ridge (all 233)", ha="right", va="bottom", color="grey")
ax1.axhline(0.7953, color="grey", ls=":", lw=1)
ax1.text(path_nz.max(), 0.7958, "no substitution info", ha="right", va="bottom", color="grey")
ax1.scatter([path_nz[sparse]], [path_sp[sparse]], s=120, facecolors="none", edgecolors="crimson", zorder=5)
ax1.set_xlabel("number of non-zero features (of 233)")
ax1.set_ylabel("within-family Spearman (CV)")
ax1.set_title("LASSO path: how many features are needed?")
fig.tight_layout()
fig.savefig("lasso_path.png", dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(20, 6.2))
n_sparse = int((L_sparse.values[iu] != 0).sum())
panels = [(ax[0], ridge, "Ridge (all pairs)"), (ax[1], L_sparse, f"LASSO (sparse, {n_sparse} pairs non-zero)"),
          (ax[2], B62, "BLOSUM62")]
for a_, M, t in panels:
    Mv = M.values.astype(float)
    v = np.nanmax(np.abs(Mv))
    im = a_.imshow(np.where(Mv == 0, np.nan, Mv) if "LASSO" in t else Mv, cmap="RdBu", vmin=-v, vmax=v)
    a_.set_xticks(range(20), AAS)
    a_.set_yticks(range(20), AAS)
    a_.set_title(t)
    for k in [5, 9, 12, 16, 19]:
        a_.axhline(k - .5, color="k", lw=.6)
        a_.axvline(k - .5, color="k", lw=.6)
    fig.colorbar(im, ax=a_, shrink=.8)
fig.suptitle("Ridge vs LASSO vs BLOSUM62 (white in LASSO = pair dropped)")
fig.tight_layout()
fig.savefig("lasso_vs_ridge.png", dpi=150)
print(f"done in {time.time() - d.t0:.0f}s")
