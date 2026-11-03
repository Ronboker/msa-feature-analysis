"""
Ridge path (report 4.3.1, Figure 7a): within-family Spearman and the weights for 28 penalties alpha.

Ridge never sets a weight to 0, so the x-axis is the penalty alpha itself (not "number of features").
Same data, demeaning and 5 family folds as ridge_matrix.py (ridge_common.py).

Usage: python ridge_path.py [merged_features_ordered.csv]
Output (in the current folder): ridge_path_results.txt, ridge_path.png
"""
import sys
import time

import matplotlib
import numpy as np

from ridge_common import DEFAULT_SRC, PairData, solve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
d = PairData(SRC)
col, gap_pairs, extra = d.col, d.gap_pairs, d.extra

cols = d.aa_pairs + gap_pairs + extra
idx = [col[c] for c in cols]
XtX, Xty = d.fam_stats(idx)
nofs_idx = [col[c] for c in gap_pairs + extra]
XtX0, Xty0 = d.fam_stats(nofs_idx)


def cv_one(XtX, Xty, idx, a):
    pred = d.cv_predict(XtX, Xty, idx, a)
    return d.r2(pred), d.within_family_spearman(pred)


alphas = np.logspace(-6, 3, 28)
rows, coefs = [], []
for a in alphas:
    r2, sp = cv_one(XtX, Xty, idx, a)
    w = solve(XtX.sum(0), Xty.sum(0), a)
    coefs.append(w)
    rows.append((a, r2, sp, np.linalg.norm(w)))
    print(f"alpha={a:9.2e}  R2={r2:.4f}  Spearman={sp:.4f}  |w|={np.linalg.norm(w):9.2f}", flush=True)
coefs = np.array(coefs)
best = max(rows, key=lambda r: r[1])
_, sp0 = cv_one(XtX0, Xty0, nofs_idx, 0.01)
LASSO_BEST = 0.8618   # from lasso_results.txt (88 features)

with open("ridge_path_results.txt", "w") as fh:
    fh.write("RIDGE path (alpha, CV R2, within-family Spearman, size of weight vector |w|), all 233 features always non-zero:\n")
    for a, r2, sp, nw in rows:
        fh.write(f"  {a:9.2e}  R2={r2:.4f}  Spearman={sp:.4f}  |w|={nw:9.2f}" + ("  <- best CV R2" if a == best[0] else "") + "\n")
    fh.write(f"\nbest alpha={best[0]:.2e}: R2={best[1]:.4f} Spearman={best[2]:.4f}\n")
    fh.write(f"reference: LASSO best Spearman={LASSO_BEST} (88 features); gap pairs + go/ge only Spearman={sp0:.4f}\n")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
A = [r[0] for r in rows]
S = [r[2] for r in rows]
ax[0].semilogx(A, S, "o-", color="#3b6fd8")
ax[0].scatter([best[0]], [best[2]], s=160, facecolors="none", edgecolors="#d62728", linewidths=1.5, zorder=5)
ax[0].axhline(LASSO_BEST, ls="--", color="gray")
ax[0].text(A[-1], LASSO_BEST, "LASSO best (88 feat.)", ha="right", va="bottom", color="gray")
ax[0].axhline(sp0, ls=":", color="gray")
ax[0].text(A[-1], sp0, "no substitution info", ha="right", va="bottom", color="gray")
ax[0].set_xlabel("penalty alpha (log scale)  <- weak penalty | strong penalty ->")
ax[0].set_ylabel("within-family Spearman (CV)")
ax[0].set_title("RIDGE path: how strong should the penalty be?")
hl = {"sp_go": "#d62728", "sp_ge": "#ff7f0e"}
for j, c in enumerate(cols):
    if c in hl:
        continue
    ax[1].semilogx(A, coefs[:, j], color="#bbbbbb", lw=0.6)
for c, colr in hl.items():
    j = cols.index(c)
    ax[1].semilogx(A, coefs[:, j], color=colr, lw=2, label=c)
ax[1].axhline(0, color="black", lw=0.6)
ax[1].axvline(best[0], color="#d62728", ls="--", lw=1)
lim = np.percentile(np.abs(coefs[A.index(best[0]):]), 99.5) * 1.2
ax[1].set_ylim(-lim, lim)
ax[1].set_xlabel("penalty alpha (log scale)")
ax[1].set_ylabel("weight")
ax[1].set_title("RIDGE: all 233 weights shrink together, none hit exactly 0")
ax[1].legend()
plt.tight_layout()
plt.savefig("ridge_path.png", dpi=130)
print("best", best, "nosub", sp0, f"[{time.time() - d.t0:.0f}s]")
