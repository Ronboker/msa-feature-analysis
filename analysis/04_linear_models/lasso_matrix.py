"""
Step 1: learn a substitution matrix from the 210 amino-acid pair features with Ridge regression.

Question: if we let the data choose a score for every amino-acid pair (instead of BLOSUM62),
what scores come out, and how similar are they to BLOSUM62 / PAM250?

Setup (mirrors Model 2's question = ranking MSAs *inside* a family):
  - features = per-pair frequencies (count / total pairs in the MSA), plus gap-pair frequencies,
    plus sp_go / sp_ge (gap opening / extension) as per-pair rates
  - label = dseq_from_true (distance from true MSA; lower = better)
  - everything is demeaned per family (code1), so the model only learns within-family differences
  - alpha chosen by 5-fold GroupKFold over families
LASSO version (same data, same family-split CV) -> lasso_results.txt, lasso_matrix.csv, lasso_path.png, lasso_vs_ridge.png
"""
import sys, time, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from Bio.Align import substitution_matrices
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "../../csv/merged_features_ordered.csv"
OUT = "."
LABEL, FAM = "dseq_from_true", "code1"
t0 = time.time()

header = pd.read_csv(SRC, nrows=0).columns
pair_cols = [c for c in header if len(c) == 3 and c[1] == "_"]
aa_pairs  = [c for c in pair_cols if "-" not in c]
gap_pairs = [c for c in pair_cols if "-" in c]
sop_cols  = ["sp_match_BLOSUM62", "sp_mismatch_BLOSUM62", "sp_match_PAM250", "sp_mismatch_PAM250"]
extra     = ["sp_go", "sp_ge"]
assert len(aa_pairs) == 210 and len(gap_pairs) == 21, (len(aa_pairs), len(gap_pairs))
use = [FAM, LABEL] + pair_cols + extra + sop_cols
dtypes = {c: "float32" for c in use if c != FAM}; dtypes[FAM] = "str"
df = pd.concat(pd.read_csv(SRC, usecols=use, dtype=dtypes, chunksize=50_000), ignore_index=True)
df = df.dropna(subset=[LABEL] + pair_cols)
print(f"loaded {len(df):,} rows, {df[FAM].nunique()} families, {time.time()-t0:.0f}s", flush=True)

# counts -> per-pair frequencies / rates, as one float32 matrix (memory-light: the VM has ~3.8GB)
ALL = pair_cols + extra + sop_cols
col = {c: i for i, c in enumerate(ALL)}
M_all = df[ALL].to_numpy(dtype="float32")
total = M_all[:, :len(pair_cols)].sum(axis=1, dtype="float64").astype("float32")
M_all /= total[:, None]
diag_cols = [c for c in aa_pairs if c[0] == c[2]]; off_cols = [c for c in aa_pairs if c[0] != c[2]]
same = M_all[:, [col[c] for c in diag_cols]].sum(1); diff = M_all[:, [col[c] for c in off_cols]].sum(1)
M_all = np.hstack([M_all, same[:, None], diff[:, None]]); col["same_aa"] = len(col); col["diff_aa"] = len(col)
fam_codes, g = np.unique(df[FAM].values, return_inverse=True)
truth = df[LABEL].to_numpy(dtype="float64")
del df

# within-family demeaning, in place (Model-2 question)
order = np.argsort(g, kind="stable"); bounds = np.r_[0, np.cumsum(np.bincount(g))]
M_all = M_all[order]; g = g[order]; truth = truth[order]
fam_slices = [slice(bounds[i], bounds[i + 1]) for i in range(len(fam_codes))]
y = truth.copy()
for s in fam_slices:
    M_all[s] -= M_all[s].mean(axis=0, dtype="float64").astype("float32")
    y[s] -= y[s].mean()

def within_family_spearman(pred):
    return np.nanmean([pd.Series(pred[s]).corr(pd.Series(truth[s]), method="spearman") for s in fam_slices])

def fam_stats(idx):
    """per-family X'X and X'y for the chosen columns (ridge via normal equations)."""
    XtX, Xty = [], []
    for s in fam_slices:
        X = M_all[s][:, idx].astype("float64")
        XtX.append(X.T @ X); Xty.append(X.T @ y[s])
    return np.array(XtX), np.array(Xty)

def solve(XtX, Xty, a):
    return np.linalg.solve(XtX + a * np.eye(len(Xty)), Xty)

rng0 = np.random.default_rng(42)
fold_of_fam = rng0.permutation(len(fam_slices)) % 5

def cv_eval(idx, alphas):
    XtX, Xty = fam_stats(idx)
    best = None
    for a in alphas:
        pred = np.zeros_like(y)
        for k in range(5):
            tr = fold_of_fam != k
            w = solve(XtX[tr].sum(0), Xty[tr].sum(0), a)
            for f in np.where(~tr)[0]:
                s = fam_slices[f]; pred[s] = M_all[s][:, idx].astype("float64") @ w
        r2 = 1 - ((y - pred) ** 2).sum() / (y ** 2).sum()
        if best is None or r2 > best[1]:
            best = (a, r2, pred)
    a, r2, pred = best
    return a, r2, within_family_spearman(pred), XtX, Xty


# ---------------- LASSO on standardized pair features (coordinate descent on the Gram matrix) ----------------
cols = aa_pairs + gap_pairs + extra
idx = [col[c] for c in cols]
XtX, Xty = fam_stats(idx)
N = len(y)
G_all, b_all = XtX.sum(0), Xty.sum(0)
scale = np.sqrt(np.diag(G_all) / N)            # std of each (demeaned) feature -> fair penalty for rare pairs

def lasso_cd(G, b, n, lam, w0=None, iters=500, tol=1e-7):
    """min (1/2n)||y - Xw||^2 + lam*||w||_1, using only G = X'X, b = X'y (standardized space)."""
    A, c = G / n, b / n
    w = np.zeros(len(c)) if w0 is None else w0.copy()
    r = c - A @ w
    d = np.diag(A)
    for _ in range(iters):
        maxd = 0.0
        for j in range(len(c)):
            wj = w[j]; rho = r[j] + d[j] * wj
            new = np.sign(rho) * max(abs(rho) - lam, 0.0) / d[j]
            if new != wj:
                r -= A[:, j] * (new - wj); w[j] = new; maxd = max(maxd, abs(new - wj))
        if maxd < tol: break
    return w

def std(G, b):  # move to standardized coordinates
    return G / np.outer(scale, scale), b / scale

Gs, bs = std(G_all, b_all)
lam_max = np.abs(bs).max() / N
lams = lam_max * np.logspace(0, -4, 30)[1:]

# CV along the path (5 folds by family, same folds as Ridge)
path_sp, path_r2, path_nz = [], [], []
preds = np.zeros((len(lams), N))
for k in range(5):
    tr = fold_of_fam != k
    Gk, bk = std(XtX[tr].sum(0), Xty[tr].sum(0)); nk = sum(fam_slices[f].stop - fam_slices[f].start for f in np.where(tr)[0])
    w = None
    for li, lam in enumerate(lams):
        w = lasso_cd(Gk, bk, nk, lam, w)
        beta = w / scale
        for f in np.where(~tr)[0]:
            s = fam_slices[f]; preds[li, s] = M_all[s][:, idx].astype("float64") @ beta
for li, lam in enumerate(lams):
    p = preds[li]
    path_r2.append(1 - ((y - p) ** 2).sum() / (y ** 2).sum())
    path_sp.append(within_family_spearman(p))

# full-data path: number of non-zero pairs + order in which pairs enter
w = None; full_w = []
for lam in lams:
    w = lasso_cd(Gs, bs, N, lam, w); full_w.append(w.copy())
full_w = np.array(full_w)
path_nz = (full_w != 0).sum(1)
best = int(np.argmax(path_r2))
# sparsest model within 0.002 Spearman of the best
within = [i for i in range(len(lams)) if path_sp[i] >= max(path_sp) - 0.002]
sparse = min(within, key=lambda i: path_nz[i])

lines = []
def out(s):
    print(s, flush=True); lines.append(s)
out("LASSO path (lambda / lambda_max, non-zero features of 233, CV R2, within-family Spearman):")
for i, lam in enumerate(lams):
    tag = "  <- best CV R2" if i == best else ("  <- sparsest within 0.002 Spearman of best" if i == sparse else "")
    out(f"  {lam/lam_max:9.2e}  nz={path_nz[i]:3d}  R2={path_r2[i]:.4f}  Spearman={path_sp[i]:.4f}{tag}")

AAS = list("AGPSTDENQHKRILMVFWYC")
def to_matrix(s):
    M = pd.DataFrame(np.nan, index=AAS, columns=AAS)
    for c in aa_pairs:
        a, b_ = c[0].upper(), c[2].upper()
        M.loc[a, b_] = M.loc[b_, a] = s[c]
    return M
iu = np.triu_indices(20)
def ref(name):
    m = substitution_matrices.load(name)
    return pd.DataFrame([[m[a][b_] for b_ in AAS] for a in AAS], index=AAS, columns=AAS)
B62, P250 = ref("BLOSUM62"), ref("PAM250")
ridge = pd.read_csv("learned_matrix.csv", index_col=0)

def summarize(i, label):
    beta = pd.Series(-full_w[i] / scale, index=cols)        # flip sign: higher = better
    L = to_matrix(beta)
    nz_aa = int((beta[aa_pairs] != 0).sum())
    lv = L.values[iu]
    out(f"\n[{label}] lambda/lambda_max={lams[i]/lam_max:.2e}: {path_nz[i]} non-zero of 233 ({nz_aa} of 210 aa pairs), CV Spearman={path_sp[i]:.4f}, CV R2={path_r2[i]:.4f}")
    for nm, R in [("BLOSUM62", B62), ("PAM250", P250)]:
        out(f"  vs {nm}: Pearson={np.corrcoef(lv, R.values[iu].astype(float))[0,1]:.3f}")
    out(f"  vs Ridge matrix: Pearson={np.corrcoef(lv, ridge.values[iu])[0,1]:.3f}")
    d = np.diag(L.values); off = L.values[np.triu_indices(20, 1)]
    out(f"  diagonal kept {int((d!=0).sum())}/20 (mean {d.mean():.2f}); off-diagonal kept {int((off!=0).sum())}/190 (mean {off.mean():.2f})")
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

# figures
fig, ax1 = plt.subplots(figsize=(8, 4.5))
ax1.plot(path_nz, path_sp, "o-", color="#2a6fdb")
ax1.axhline(0.8609, color="grey", ls="--", lw=1); ax1.text(path_nz.max(), 0.8612, "Ridge (all 233)", ha="right", va="bottom", color="grey")
ax1.axhline(0.7953, color="grey", ls=":", lw=1); ax1.text(path_nz.max(), 0.7958, "no substitution info", ha="right", va="bottom", color="grey")
ax1.scatter([path_nz[sparse]], [path_sp[sparse]], s=120, facecolors="none", edgecolors="crimson", zorder=5)
ax1.set_xlabel("number of non-zero features (of 233)"); ax1.set_ylabel("within-family Spearman (CV)")
ax1.set_title("LASSO path: how many features are needed?")
fig.tight_layout(); fig.savefig("lasso_path.png", dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(20, 6.2))
for a_, M, t in [(ax[0], ridge, "Ridge (all pairs)"), (ax[1], L_sparse, f"LASSO (sparse, {int((L_sparse.values[iu]!=0).sum())} pairs non-zero)"), (ax[2], B62, "BLOSUM62")]:
    Mv = M.values.astype(float); v = np.nanmax(np.abs(Mv))
    im = a_.imshow(np.where(Mv == 0, np.nan, Mv) if "LASSO" in t else Mv, cmap="RdBu", vmin=-v, vmax=v)
    a_.set_xticks(range(20), AAS); a_.set_yticks(range(20), AAS); a_.set_title(t)
    for k in [5, 9, 12, 16, 19]:
        a_.axhline(k - .5, color="k", lw=.6); a_.axvline(k - .5, color="k", lw=.6)
    fig.colorbar(im, ax=a_, shrink=.8)
fig.suptitle("Ridge vs LASSO vs BLOSUM62 (white in LASSO = pair dropped)")
fig.tight_layout(); fig.savefig("lasso_vs_ridge.png", dpi=150)
print(f"done in {time.time()-t0:.0f}s")
