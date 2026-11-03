"""
[ridge_path.py: auto-built from the setup part of ridge_matrix.py - same data, same per-family demeaning, same 5 family folds]
Step 1: learn a substitution matrix from the 210 amino-acid pair features with Ridge regression.

Question: if we let the data choose a score for every amino-acid pair (instead of BLOSUM62),
what scores come out, and how similar are they to BLOSUM62 / PAM250?

Setup (mirrors Model 2's question = ranking MSAs *inside* a family):
  - features = per-pair frequencies (count / total pairs in the MSA), plus gap-pair frequencies,
    plus sp_go / sp_ge (gap opening / extension) as per-pair rates
  - label = dseq_from_true (distance from true MSA; lower = better)
  - everything is demeaned per family (code1), so the model only learns within-family differences
  - alpha chosen by 5-fold GroupKFold over families
Output (in this folder): learned_matrix.csv, results.txt, heatmaps.png, scatter.png
"""
import sys, time, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

SRC = sys.argv[1] if len(sys.argv) > 1 else "../csv/merged_features_ordered.csv"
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


# ---------------- Ridge path (new part) ----------------
# Ridge never sets a weight to 0, so the x-axis is the penalty alpha itself (not "number of features").
cols = aa_pairs + gap_pairs + extra
idx = [col[c] for c in cols]
XtX, Xty = fam_stats(idx)
nofs_idx = [col[c] for c in gap_pairs + extra]
XtX0, Xty0 = fam_stats(nofs_idx)

def cv_one(XtX, Xty, idx, a):
    pred = np.zeros_like(y)
    for k in range(5):
        tr = fold_of_fam != k
        w = solve(XtX[tr].sum(0), Xty[tr].sum(0), a)
        for f in np.where(~tr)[0]:
            s = fam_slices[f]; pred[s] = M_all[s][:, idx].astype("float64") @ w
    return 1 - ((y - pred) ** 2).sum() / (y ** 2).sum(), within_family_spearman(pred)

alphas = np.logspace(-6, 3, 28)
rows, coefs = [], []
for a in alphas:
    r2, sp = cv_one(XtX, Xty, idx, a)
    w = solve(XtX.sum(0), Xty.sum(0), a)
    coefs.append(w); rows.append((a, r2, sp, np.linalg.norm(w)))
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
A = [r[0] for r in rows]; S = [r[2] for r in rows]
ax[0].semilogx(A, S, "o-", color="#3b6fd8")
ax[0].scatter([best[0]], [best[2]], s=160, facecolors="none", edgecolors="#d62728", linewidths=1.5, zorder=5)
ax[0].axhline(LASSO_BEST, ls="--", color="gray"); ax[0].text(A[-1], LASSO_BEST, "LASSO best (88 feat.)", ha="right", va="bottom", color="gray")
ax[0].axhline(sp0, ls=":", color="gray"); ax[0].text(A[-1], sp0, "no substitution info", ha="right", va="bottom", color="gray")
ax[0].set_xlabel("penalty alpha (log scale)  <- weak penalty | strong penalty ->")
ax[0].set_ylabel("within-family Spearman (CV)"); ax[0].set_title("RIDGE path: how strong should the penalty be?")
hl = {"sp_go": "#d62728", "sp_ge": "#ff7f0e"}
for j, c in enumerate(cols):
    if c in hl: continue
    ax[1].semilogx(A, coefs[:, j], color="#bbbbbb", lw=0.6)
for c, colr in hl.items():
    j = cols.index(c); ax[1].semilogx(A, coefs[:, j], color=colr, lw=2, label=c)
ax[1].axhline(0, color="black", lw=0.6)
ax[1].axvline(best[0], color="#d62728", ls="--", lw=1)
lim = np.percentile(np.abs(coefs[A.index(best[0]):]), 99.5) * 1.2
ax[1].set_ylim(-lim, lim)
ax[1].set_xlabel("penalty alpha (log scale)"); ax[1].set_ylabel("weight")
ax[1].set_title("RIDGE: all 233 weights shrink together, none hit exactly 0"); ax[1].legend()
plt.tight_layout(); plt.savefig("ridge_path.png", dpi=130)
print("best", best, "nosub", sp0, f"[{time.time()-t0:.0f}s]")
