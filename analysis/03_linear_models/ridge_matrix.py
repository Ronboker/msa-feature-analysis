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
Output (in this folder): learned_matrix.csv, results.txt, heatmaps.png, scatter.png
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
    a, r2, sp, XtX, Xty = cv_eval([col[c] for c in cols], alphas)
    res[name] = (a, XtX, Xty)
    s = f"{name:52s}  alpha={a:g}  CV R2={r2:.4f}  within-family Spearman={sp:.4f}"
    print(s, f"[{time.time()-t0:.0f}s]", flush=True); lines.append(s)

raw = -(M_all[:, col["sp_match_BLOSUM62"]] + M_all[:, col["sp_mismatch_BLOSUM62"]]).astype("float64")
s = f"{'raw BLOSUM62 SoP score alone (no fitting)':52s}  within-family Spearman={within_family_spearman(raw):.4f}"
print(s, flush=True); lines.append(s)

# final fit of the pair model on all families -> learned matrix
cols = aa_pairs + gap_pairs + extra
best_a, XtX, Xty = res["pairs (210 aa + 21 gap) + go/ge"]
coef = pd.Series(solve(XtX.sum(0), Xty.sum(0), best_a), index=cols)
score = -coef  # dseq is a distance -> flip so that higher = better, like BLOSUM

AAS = list("AGPSTDENQHKRILMVFWYC")   # Dayhoff group order: small | acid/amide | basic | hydrophobic | aromatic | C
def to_matrix(s):
    M = pd.DataFrame(np.nan, index=AAS, columns=AAS)
    for c in aa_pairs:
        a, b = c[0].upper(), c[2].upper()
        M.loc[a, b] = M.loc[b, a] = s[c]
    return M
L = to_matrix(score)
L = L - np.nanmean(L.values)   # constant shift is unidentified (frequencies sum to 1) -> centre it
L.to_csv(f"{OUT}/learned_matrix.csv", float_format="%.4f")

iu = np.triu_indices(20)
def ref(name):
    m = substitution_matrices.load(name)
    return pd.DataFrame([[m[a][b] for b in AAS] for a in AAS], index=AAS, columns=AAS)
B62, P250 = ref("BLOSUM62"), ref("PAM250")
lv = L.values[iu]
for nm, R in [("BLOSUM62", B62), ("PAM250", P250)]:
    rv = R.values[iu].astype(float)
    pr = np.corrcoef(lv, rv)[0, 1]
    sr = pd.Series(lv).corr(pd.Series(rv), method="spearman")
    s = f"learned matrix vs {nm}: Pearson={pr:.3f}  Spearman={sr:.3f}  (210 entries)"
    print(s, flush=True); lines.append(s)
diag, off = np.diag(L.values), L.values[np.triu_indices(20, 1)]
s = f"learned matrix: mean diagonal (same aa) = {diag.mean():.3f}, mean off-diagonal = {off.mean():.3f}"
print(s); lines.append(s)

# bootstrap over families for stability of the correlation with BLOSUM62
rng = np.random.default_rng(0); boots = []
for b in range(50):
    cnt = np.bincount(rng.integers(0, len(fam_slices), len(fam_slices)), minlength=len(fam_slices))
    cb = pd.Series(-solve(np.tensordot(cnt, XtX, 1), cnt @ Xty, best_a), index=cols)
    boots.append(np.corrcoef(to_matrix(cb).values[iu], B62.values[iu].astype(float))[0, 1])
s = f"bootstrap (50x over families) Pearson vs BLOSUM62: mean={np.mean(boots):.3f}  2.5-97.5%=[{np.percentile(boots,2.5):.3f}, {np.percentile(boots,97.5):.3f}]"
print(s); lines.append(s)
s = "gap-pair scores (higher = better): " + ", ".join(f"{c}={score[c]:.2f}" for c in sorted(gap_pairs, key=lambda c: -score[c]))
lines.append(s)
s = f"go/ge scores (higher = better): sp_go={score['sp_go']:.3f}, sp_ge={score['sp_ge']:.3f}"
print(s); lines.append(s)
open(f"{OUT}/results.txt", "w").write("\n".join(lines) + "\n")

# figures
fig, ax = plt.subplots(1, 2, figsize=(14, 6.2))
for a_, M, t in [(ax[0], L, "Learned from data (Ridge, higher = better)"), (ax[1], B62, "BLOSUM62")]:
    v = np.nanmax(np.abs(M.values))
    im = a_.imshow(M.values.astype(float), cmap="RdBu", vmin=-v, vmax=v)
    a_.set_xticks(range(20), AAS); a_.set_yticks(range(20), AAS); a_.set_title(t)
    for k in [5, 9, 12, 16, 19]:
        a_.axhline(k - .5, color="k", lw=.6); a_.axvline(k - .5, color="k", lw=.6)
    fig.colorbar(im, ax=a_, shrink=.8)
fig.suptitle("Substitution scores: learned vs BLOSUM62 (amino acids ordered by Dayhoff groups)")
fig.tight_layout(); fig.savefig(f"{OUT}/heatmaps.png", dpi=150)

fig, a_ = plt.subplots(figsize=(6, 5.5))
rv = B62.values[iu].astype(float); isd = iu[0] == iu[1]
a_.scatter(rv[~isd], lv[~isd], s=14, alpha=.6, label="different aa")
a_.scatter(rv[isd], lv[isd], s=30, c="crimson", label="same aa (diagonal)")
a_.set_xlabel("BLOSUM62 score"); a_.set_ylabel("learned score")
a_.set_title(f"Learned vs BLOSUM62 (Pearson {np.corrcoef(lv, rv)[0,1]:.2f})"); a_.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/scatter.png", dpi=150)
print(f"done in {time.time()-t0:.0f}s")
