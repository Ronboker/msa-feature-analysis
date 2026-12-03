"""P-values for the Ridge comparisons of report 4.3 (learned 210 weights vs BLOSUM62 vs identity vs none).
Same data, folds and alphas as analysis/03_linear_models. Per-family Spearman, paired Wilcoxon over families.
Caches the loaded matrix in ~/ridge_cache.pkl (outside the project). Writes ridge_pvalues.csv."""
import os, sys, pickle, time
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../analysis/03_linear_models"))
from ridge_common import DEFAULT_SRC, PairData
CACHE = os.path.expanduser("~/ridge_cache.pkl")
if os.path.exists(CACHE):
    d = pickle.load(open(CACHE, "rb"))
else:
    d = PairData(DEFAULT_SRC); pickle.dump(d, open(CACHE, "wb"), protocol=4); print("cached"); sys.exit(0)
alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10]
col, aa, gp, ex = d.col, d.aa_pairs, d.gap_pairs, d.extra
sets = {"learned210": [col[c] for c in aa + gp + ex],
        "BLOSUM62": [col[c] for c in ["sp_match_BLOSUM62", "sp_mismatch_BLOSUM62"] + gp + ex],
        "identity": [col["same_aa"], col["diff_aa"]] + [col[c] for c in gp + ex],
        "none": [col[c] for c in gp + ex]}
per = {}
for k, idx in sets.items():
    XtX, Xty = d.fam_stats(idx)
    best = None
    for a in alphas:
        p = d.cv_predict(XtX, Xty, idx, a); r2 = d.r2(p)
        if best is None or r2 > best[0]: best = (r2, p)
    pred = best[1]
    per[k] = np.array([pd.Series(pred[s]).corr(pd.Series(d.truth[s]), method="spearman") for s in d.fam_slices])
    print(k, np.nanmean(per[k]), flush=True)
rows = []
for a, b in [("BLOSUM62", "learned210"), ("identity", "learned210"), ("identity", "BLOSUM62"), ("none", "identity"), ("none", "learned210")]:
    m = ~np.isnan(per[a]) & ~np.isnan(per[b])
    diff = per[b][m] - per[a][m]
    rows.append(dict(comparison=f"Ridge {b} vs {a}", n_families=int(m.sum()), mean_a=per[a][m].mean(),
                     mean_b=per[b][m].mean(), diff=diff.mean(), p=wilcoxon(per[b][m], per[a][m]).pvalue))
out = pd.DataFrame(rows); out.to_csv(os.path.join(HERE, "ridge_pvalues.csv"), index=False); print(out.to_string())
