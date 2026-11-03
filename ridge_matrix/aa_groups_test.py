"""
[aa_groups_test.py: auto-built from the setup part of ridge_matrix.py - same data, same per-family demeaning, same 5 family folds]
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


# ---------------- amino-acid group test (new part) ----------------
# Question: if the 210 aa-pair frequencies are summed into pairs of amino-acid GROUPS
# (by charge, chemistry, ...), how much ranking power is kept?
# Each grouping -> features = group-pair frequencies + gap-vs-group frequencies + "-_-" + sp_go/sp_ge.
# Summing columns is linear, so summing the already per-family-demeaned frequencies is exact.
GROUPINGS = {
    "charge (5): +, -, polar, hydrophobic, special": {
        "positive": "KRH", "negative": "DE", "polar": "STNQ", "hydrophobic": "AVILMFWY", "special": "CGP"},
    "Dayhoff (6)": {
        "small": "AGPST", "acid_amide": "DENQ", "basic": "HKR", "hydrophobic": "ILMV", "aromatic": "FWY", "cys": "C"},
    "charge only (3): +, -, neutral": {
        "positive": "KRH", "negative": "DE", "neutral": "AVILMFWYSTNQCGP"},
    "hydrophobic vs polar (2)": {
        "hydrophobic": "AVILMFWYC", "polar": "GPSTNQDEKRH"},
}
global_gap = [c for c in gap_pairs if c == "-_-"]
def grouped_columns(groups):
    g_of = {a.lower(): g for g, s in groups.items() for a in s}
    names = list(groups)
    feats = {}
    for i, g1 in enumerate(names):
        for g2 in names[i:]:
            members = [c for c in aa_pairs if {g_of[c[0]], g_of[c[2]]} == {g1, g2} and (g1 != g2 or g_of[c[0]] == g_of[c[2]] == g1)]
            feats[f"{g1}|{g2}"] = members
    for g in names:
        feats[f"gap|{g}"] = [c for c in gap_pairs if c != "-_-" and g_of[c.replace("-", "").replace("_", "")] == g]
    return feats

alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10]
lines = []
def report(name, n, a, r2, sp):
    s = f"{name:50s} n_feat={n:4d}  alpha={a:g}  CV R2={r2:.4f}  within-family Spearman={sp:.4f}"
    print(s, flush=True); lines.append(s)

base = [col[c] for c in extra]
a, r2, sp, _, _ = cv_eval([col[c] for c in aa_pairs + gap_pairs + extra], alphas)
report("full: 210 aa pairs + 21 gap pairs + go/ge", 233, a, r2, sp)
a, r2, sp, _, _ = cv_eval([col["same_aa"], col["diff_aa"]] + [col[c] for c in gap_pairs + extra], alphas)
report("identity (same/different aa) + 21 gap pairs + go/ge", 25, a, r2, sp)
a, r2, sp, _, _ = cv_eval([col[c] for c in gap_pairs + extra], alphas)
report("no substitution info: 21 gap pairs + go/ge", 23, a, r2, sp)

for gname, groups in GROUPINGS.items():
    feats = grouped_columns(groups)
    assert sum(len(v) for k, v in feats.items() if not k.startswith("gap|")) == 210, gname
    assert sum(len(v) for k, v in feats.items() if k.startswith("gap|")) == 20, gname
    new = np.stack([M_all[:, [col[c] for c in mem]].sum(1) for mem in feats.values()], axis=1).astype("float32")
    start = M_all.shape[1]
    M_all = np.hstack([M_all, new]); del new
    idx = list(range(start, M_all.shape[1])) + [col[c] for c in global_gap + extra]
    a, r2, sp, _, _ = cv_eval(idx, alphas)
    report(f"groups {gname}", len(idx), a, r2, sp)
    M_all = M_all[:, :start]

with open("aa_groups_results.txt", "w") as fh:
    fh.write("Amino-acid GROUP features vs full 210 pairs (Ridge, per-family demeaned, 5 family folds, label dseq_from_true)\n")
    for gname, groups in GROUPINGS.items():
        fh.write(f"  {gname}: " + ", ".join(f"{k}={v}" for k, v in groups.items()) + "\n")
    fh.write("\n" + "\n".join(lines) + "\n")
print(f"done [{time.time()-t0:.0f}s]")
