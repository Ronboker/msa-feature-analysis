"""
Linear (Ridge) counterpart of the network experiment A vs D, on the exact feature sets of
csv/Model_A.csv and csv/Model_D.csv (same 544,637 MSAs, label dseq_from_true), plus clean controls:
  A  = 65 base + 4 indel (sp_go/_norm, sp_ge/_norm) + 231 pair counts           (300)  -- Model_A.csv
  D  = 65 base + all 88 SoP columns                                             (153)  -- Model_D.csv
  E  = 65 base + 4 indel + sp_match/mismatch for BLOSUM62 and PAM250             (73)  -- A with matrices instead of pairs
  I  = 65 base + 4 indel + sp_match_count + sp_mismatch_count (identical / different)  (71)
  N  = 65 base + 4 indel  (no substitution information)                          (69)
Two questions, like the two network models:
  within-family (features & label centred per family, ~Model 2): mean within-family Spearman
  global (no per-family centring, ~Model 1): Pearson over all test MSAs + mean within-family Spearman
All features standardized; Ridge alpha chosen by 5-fold CV split by family.
"""
import time, numpy as np, pandas as pd
t0 = time.time()
CSV = "../../csv/"
meta = {"code", "code1", "aligner", "ssp_from_true", "dseq_from_true", "dpos_from_true"}
A = [c for c in pd.read_csv(CSV + "Model_A.csv", nrows=0).columns if c not in meta]
D = [c for c in pd.read_csv(CSV + "Model_D.csv", nrows=0).columns if c not in meta]
pairs = [c for c in A if len(c) == 3 and c[1] == "_"]
indel = ["sp_go", "sp_go_norm", "sp_ge", "sp_ge_norm"]
base = [c for c in A if c not in pairs and c not in indel]
mats = ["sp_match_BLOSUM62", "sp_mismatch_BLOSUM62", "sp_match_PAM250", "sp_mismatch_PAM250"]
sets = {
    "A: base + indel + 231 pairs":                      A,
    "D: base + all 88 SoP":                             D,
    "E: base + indel + BLOSUM62/PAM250 SoP":            base + indel + mats,
    "I: base + indel + identical/different counts":     base + indel + ["sp_match_count", "sp_mismatch_count"],
    "N: base + indel (no substitution info)":           base + indel,
}
sop = [c for c in D if c.startswith("sp_")]
weighted = [c for c in sop if "HENIKOFF" in c or "CLUSTAL" in c]
plain = [c for c in sop if c not in weighted]
sets = {
    "D: base + all 88 SoP":                                 D,
    "D minus weighted SoP (Henikoff/Clustal weights)":      base + plain,
    "E + weighted SoP only":                                base + indel + mats + weighted,
    "A + weighted SoP":                                     A + weighted,
}
print("plain SoP:", len(plain), " weighted SoP:", len(weighted), weighted[:3])
assert len(base) == 65, len(base)
allc = list(dict.fromkeys(A + D))
col = {c: i for i, c in enumerate(allc)}
use = ["code1", "dseq_from_true"] + allc
dt = {c: "float32" for c in allc}; dt["dseq_from_true"] = "float64"; dt["code1"] = "str"
df = pd.concat(pd.read_csv(CSV + "merged_features_ordered.csv", usecols=use, dtype=dt, chunksize=40_000), ignore_index=True)
df = df.dropna()
fams, g = np.unique(df["code1"].values, return_inverse=True)
order = np.argsort(g, kind="stable"); g = g[order]
X = df[allc].to_numpy(dtype="float32")[order]; ytrue = df["dseq_from_true"].to_numpy()[order]
del df
bounds = np.r_[0, np.cumsum(np.bincount(g))]
S = [slice(bounds[i], bounds[i + 1]) for i in range(len(fams))]
N = len(ytrue)
print(f"loaded {N:,} rows, {len(fams)} families, {len(allc)} columns [{time.time()-t0:.0f}s]", flush=True)

# global centring (in place), keep per-family means so both views can be rebuilt
gmean = X.mean(0, dtype="float64").astype("float32"); X -= gmean
ymean = ytrue.mean(); yg = ytrue - ymean
fam_mean = np.array([X[s].mean(0, dtype="float64") for s in S])          # (F, p) in globally-centred space
fam_ymean = np.array([yg[s].mean() for s in S])

def stats(idx, within):
    G, b = [], []
    for f, s in enumerate(S):
        Z = X[s][:, idx].astype("float64")
        yy = yg[s]
        if within:
            Z = Z - fam_mean[f, idx]; yy = yy - fam_ymean[f]
        G.append(Z.T @ Z); b.append(Z.T @ yy)
    return np.array(G), np.array(b)

rng = np.random.default_rng(42); fold = rng.permutation(len(S)) % 5
alphas = np.logspace(-3, 4, 15)

def wspear(p):
    return np.nanmean([pd.Series(p[s]).corr(pd.Series(ytrue[s]), method="spearman") for s in S])

def run(idx, within):
    G, b = stats(idx, within)
    best = None
    for a in alphas:
        pred = np.zeros(N)
        for k in range(5):
            tr = fold != k
            Gt, bt = G[tr].sum(0), b[tr].sum(0)
            sc = np.sqrt(np.maximum(np.diag(Gt), 1e-12))
            w = np.linalg.solve(Gt / np.outer(sc, sc) + a * np.eye(len(bt)), bt / sc) / sc
            for f in np.where(~tr)[0]:
                s = S[f]; Z = X[s][:, idx].astype("float64")
                if within: Z = Z - fam_mean[f, idx]
                pred[s] = Z @ w
        yref = (yg - np.repeat(fam_ymean, np.diff(bounds))) if within else yg
        r2 = 1 - ((yref - pred) ** 2).sum() / (yref ** 2).sum()
        if best is None or r2 > best[1]: best = (a, r2, pred)
    a, r2, pred = best
    return a, r2, (np.corrcoef(pred, ytrue)[0, 1] if not within else np.nan), wspear(pred)

lines = []
def out(s): print(s, flush=True); lines.append(s)
for within, title in [(True, "WITHIN-FAMILY (~Model 2, ranking)"), (False, "GLOBAL (~Model 1, regression)")]:
    out(f"\n{title}")
    for name, cols in sets.items():
        a, r2, pr, sp = run([col[c] for c in cols], within)
        extra = f"  Pearson(all MSAs)={pr:.4f}" if not within else ""
        out(f"  {name:48s} n={len(cols):3d}  alpha={a:8.3g}  R2={r2:.4f}{extra}  within-family Spearman={sp:.4f}   [{time.time()-t0:.0f}s]")
open("compare_AD_weights_results.txt", "w").write("\n".join(lines) + "\n")
print(f"done in {time.time()-t0:.0f}s")
