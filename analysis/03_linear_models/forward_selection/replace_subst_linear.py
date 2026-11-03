"""Quick linear (Ridge) answer: can pairs replace the 12 pure-substitution SoP features (match/mismatch)?
Same setup as fs_run.py (per-family demeaned, standardized; 5 family folds for CV, 68 held-out test families)."""
import os, numpy as np, pandas as pd
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../csv")   # LAB1/csv, next to the repository
S = np.load("fs_stats.npz"); feats = list(S["feats"]); XtX, Xty, yty, nrow = S["XtX"], S["Xty"], S["yty"], S["nrow"]
TR = [0, 1, 2, 3, 4]; tot = XtX[TR].sum(0); totb = Xty[TR].sum(0); var_y = yty[TR].sum() / nrow[TR].sum()
c = os.path.expanduser("~/fs_cache"); Xt, yt, gt = np.load(f"{c}/X_test.npy"), np.load(f"{c}/y_test.npy"), np.load(f"{c}/g_test.npy")
fam_idx = [np.where(gt == f)[0] for f in np.unique(gt)]
def cv_r2(idx, a):
    sse = 0.0
    for k in TR:
        A = tot[np.ix_(idx, idx)] - XtX[k][np.ix_(idx, idx)] + a * np.eye(len(idx)); b = totb[idx] - Xty[k][idx]
        w = np.linalg.solve(A, b); sse += yty[k] - 2 * w @ Xty[k][idx] + w @ XtX[k][np.ix_(idx, idx)] @ w
    return 1 - sse / nrow[TR].sum() / var_y
def test_sp(idx, a):
    w = np.linalg.solve(tot[np.ix_(idx, idx)] + a * np.eye(len(idx)), totb[idx]); p = Xt[:, idx].astype("float64") @ w
    return float(np.nanmean([pd.Series(p[r]).corr(pd.Series(yt[r]), method="spearman") for r in fam_idx]))
D = [f for f in pd.read_csv(f"{CSV}/Model_D.csv", nrows=0).columns if f in feats]
pairs = [f for f in feats if len(f) == 3 and f[1] == "_"]
subst = [f for f in D if f.startswith("sp_") and ("_match" in f or "_mismatch" in f)]
sets = {"D (all SoP)": D, "D - 12 substitution SoP": [f for f in D if f not in subst],
        "D - 12 + 231 pairs": [f for f in D if f not in subst] + pairs, "D + 231 pairs (all 384)": D + pairs}
lines = ["Linear (Ridge) check: can the 231 pairs replace the 12 pure-substitution SoP features? (alpha chosen per set by CV)"]
for name, cols in sets.items():
    idx = [feats.index(f) for f in cols]
    best = max([0.1, 1, 10, 100, 1000], key=lambda a: cv_r2(idx, a))
    s = f"  {name:28s} n={len(idx):3d}  alpha={best:<6g} CV R2={cv_r2(idx, best):.4f}  test within-family Spearman={test_sp(idx, best):.4f}"
    print(s, flush=True); lines.append(s)
open("replace_subst_linear_results.txt", "w").write("\n".join(lines) + "\n")
