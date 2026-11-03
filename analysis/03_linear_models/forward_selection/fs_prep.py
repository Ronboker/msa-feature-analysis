"""
Step 1 of greedy forward feature selection with Ridge (Ron's idea, 2026-10-15).

Data: csv/merged_features_ordered.csv (all 384 features; Model A = the 300 without the 84 BLOSUM/PAM/weighted SoP).
Question = Model 2's: rank alternative MSAs of the same family -> every feature and the label are DEMEANED PER FAMILY.
Features are used as the network sees them (raw values, pair COUNTS), then standardized.

Honest evaluation:
  - 20% of families are held out as a TEST set and never used for selection.
  - The other 80% are split into 5 family folds; selection uses mean CV MSE over those folds.
Ridge has a closed form, so per-fold X'X, X'y, y'y are computed once here; fs_run.py then scores any feature
subset from these matrices without touching the data again.
Outputs (in this folder): fs_stats.npz (small). Big cache (demeaned X for test-set Spearman) goes to $HOME/fs_cache.
"""
import os, time, numpy as np, pandas as pd
t0 = time.time()
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../csv")   # LAB1/csv, next to the repository
SRC = f"{CSV}/merged_features_ordered.csv"
KEYS = {"code", "code1", "aligner", "ssp_from_true", "dseq_from_true", "dpos_from_true"}
LABEL, FAM = "dseq_from_true", "code1"
header = list(pd.read_csv(SRC, nrows=0).columns)
feats = [c for c in header if c not in KEYS]
dt = {c: "float32" for c in feats}; dt[FAM] = str; dt[LABEL] = "float64"
df = pd.concat(pd.read_csv(SRC, usecols=feats + [FAM, LABEL], dtype=dt, chunksize=50_000), ignore_index=True)
df = df.dropna(subset=[LABEL])
fam = df[FAM].values; y = df[LABEL].to_numpy("float64")
X = df[feats].to_numpy("float32"); del df
X = np.nan_to_num(X, nan=0.0)
codes, g = np.unique(fam, return_inverse=True)
order = np.argsort(g, kind="stable"); X = X[order]; y = y[order]; g = g[order]
bounds = np.r_[0, np.cumsum(np.bincount(g))]
for i in range(len(codes)):
    s = slice(bounds[i], bounds[i + 1])
    X[s] -= X[s].mean(0, dtype="float64").astype("float32"); y[s] -= y[s].mean()
rng = np.random.default_rng(1234)
perm = rng.permutation(len(codes))
n_test = int(round(0.2 * len(codes)))
fold_of = np.empty(len(codes), int); fold_of[perm[:n_test]] = -1
fold_of[perm[n_test:]] = np.arange(len(codes) - n_test) % 5
row_fold = fold_of[g]
sd = X[row_fold >= 0].std(0, dtype="float64"); sd[sd == 0] = 1.0
X /= sd.astype("float32")
XtX = np.zeros((6, len(feats), len(feats))); Xty = np.zeros((6, len(feats))); yty = np.zeros(6); nrow = np.zeros(6)
for k, f in enumerate([0, 1, 2, 3, 4, -1]):
    m = row_fold == f
    Xf = X[m].astype("float64"); yf = y[m]
    XtX[k] = Xf.T @ Xf; Xty[k] = Xf.T @ yf; yty[k] = yf @ yf; nrow[k] = m.sum()
np.savez("fs_stats.npz", feats=np.array(feats), XtX=XtX, Xty=Xty, yty=yty, nrow=nrow, fold_names=np.array([0,1,2,3,4,-1]))
cache = os.path.expanduser("~/fs_cache"); os.makedirs(cache, exist_ok=True)
tm = row_fold == -1
np.save(f"{cache}/X_test.npy", X[tm]); np.save(f"{cache}/y_test.npy", y[tm]); np.save(f"{cache}/g_test.npy", g[tm])
print(f"rows={len(y):,} families={len(codes)} (test {n_test}) features={len(feats)}  [{time.time()-t0:.0f}s]")
