"""Task 2: is a SoP with the simulator's own matrix (LG) better than BLOSUM62 / PAM250?
(a) raw score alone: within-family Spearman with accuracy (no fitting)
(b) linear Ridge, same setup as ridge_matrix.py: score + 21 gap pairs + sp_go + sp_ge, demeaned per family,
    5-fold GroupKFold over families -> within-family Spearman on held-out families.
Reads ../../../../csv/merged_features_ordered.csv (read only). No training of networks, no server."""
import os, sys, time, numpy as np, pandas as pd
from scipy.stats import spearmanr
from Bio.Align import substitution_matrices as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lg_matrix import logodds, as_dict
SRC = sys.argv[1] if len(sys.argv) > 1 else "../../../../csv/merged_features_ordered.csv"
LABEL, FAM = "dseq_from_true", "code1"
t0 = time.time()
h = pd.read_csv(SRC, nrows=0).columns
pairs = [c for c in h if len(c) == 3 and c[1] == "_"]; aa = [c for c in pairs if "-" not in c]; gp = [c for c in pairs if "-" in c]
use = [FAM, LABEL] + pairs + ["sp_go", "sp_ge"]
dt = {c: "float32" for c in use}; dt[FAM] = "str"
df = pd.concat(pd.read_csv(SRC, usecols=use, dtype=dt, chunksize=50_000), ignore_index=True).dropna(subset=[LABEL] + pairs)
fam = pd.factorize(df[FAM])[0]; y = df[LABEL].to_numpy("float64")
A = df[aa].to_numpy("float32"); G = df[gp + ["sp_go", "sp_ge"]].to_numpy("float32")
tot = df[pairs].to_numpy("float32").sum(1, dtype="float64"); del df
print(f"loaded {len(y):,} rows, {fam.max()+1} families, {time.time()-t0:.0f}s", flush=True)
B, P = sm.load("BLOSUM62"), sm.load("PAM250")
def vec(f): return np.array([f(c[0].upper(), c[2].upper()) for c in aa], dtype="float64")
mats = {"BLOSUM62": vec(lambda a, b: B[a][b]), "PAM250": vec(lambda a, b: P[a][b]),
        "identity (match=1)": vec(lambda a, b: float(a == b))}
for t in (0.1, 0.5, 1.0, 2.0):
    for al in (None, 0.5):
        d = as_dict(logodds(t, al)[0]); mats[f"LG t={t}" + ("" if al is None else " +G0.5")] = vec(lambda a, b, d=d: d[(a, b)])
order = np.argsort(fam, kind="stable"); bounds = np.r_[0, np.cumsum(np.bincount(fam))]
sl = [order[bounds[i]:bounds[i+1]] for i in range(len(bounds) - 1)]
def wf_spear(score):   # higher score = better MSA = lower dseq
    return np.nanmean([spearmanr(score[s], -y[s])[0] for s in sl])
# linear setup
Gf = G / tot[:, None]
def demean(M):
    M = M.copy()
    for s in sl: M[s] -= M[s].mean(0)
    return M
Gd = demean(Gf.astype("float64")); yd = y.copy()
for s in sl: yd[s] -= yd[s].mean()
fold = np.random.default_rng(42).permutation(len(sl)) % 5
def cv_linear(feat):
    X = np.column_stack([demean(feat[:, None] / tot[:, None]), Gd]); best = -1
    for a in (0.01, 0.1, 1.0):
        sp = []
        for k in range(5):
            tr = np.concatenate([sl[i] for i in range(len(sl)) if fold[i] != k])
            w = np.linalg.solve(X[tr].T @ X[tr] + a * np.eye(X.shape[1]), X[tr].T @ yd[tr])
            sp += [spearmanr(X[sl[i]] @ w, y[sl[i]])[0] for i in range(len(sl)) if fold[i] == k]
        best = max(best, np.nanmean(sp))
    return best
rows = []
for n, v in mats.items():
    s = A.astype("float64") @ v
    rows.append(dict(matrix=n, raw_score_alone=wf_spear(s), raw_norm_alone=wf_spear(s / tot), linear_with_gaps=cv_linear(s)))
    print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
res = pd.DataFrame(rows).round(4).sort_values("linear_with_gaps", ascending=False)
pd.set_option("display.width", 200); print(res.to_string(index=False))
print("\nreference (analysis/03_linear_models/results.txt): learned 210 pairs + gaps = 0.8609, BLOSUM62 = 0.8623")
os.makedirs("results", exist_ok=True); res.to_csv("results/sop_lg_linear.csv", index=False)
