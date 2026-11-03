"""
Evaluate the consistency scores on the families in cache/ (report 4.5; no server, no network training).
Inside each aligner (group = family x aligner), "ranking" = Spearman with accuracy (= -d_seq), higher = better.
  1. single scores: cons_respair, cons_respair_gap, cons_column vs SoP (default) and soft-gap SoP (GO -6, GE -0.2)
  2. Ridge, leave-one-family-out, features rank-scaled per family x aligner (like Model 2):
       Model D features | Model D + 3 consistency | Model E features | Model E + 3 consistency | consistency only
     -> does consistency add information beyond the existing features, and does E still match D with it?
Writes results/consistency_eval_<n>fams.csv (results_balibase/ with --dataset balibase)
Usage: python consistency_evaluate.py [--dataset orthomam|balibase]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
DATASET = sys.argv[sys.argv.index("--dataset") + 1] if "--dataset" in sys.argv else "orthomam"
if DATASET == "orthomam":
    D_CSV = LAB / "csv" / "Model_D.csv"
else:
    D_CSV = LAB / "the data" / "balibase_features_w_aligner_090426.csv"
E_CSV = LAB / "csv" / "replace_unweighted_sop" / "Model_D_subst2pairs.csv"
OUT = HERE / ("results" if DATASET == "orthomam" else "results_balibase")
OUT.mkdir(exist_ok=True)
CACHE_DIR = HERE / ("cache" if DATASET == "orthomam" else "cache_balibase")
Y, SOP, SOFT = "dseq_from_true", "sp_BLOSUM62_GO_-10_GE_-0.5", "sp_BLOSUM62_GO_-6_GE_-0.2"
CONS = ["cons_respair", "cons_respair_gap", "cons_column"]
NOT_FEAT = {"code", "code1", "ssp_from_true", "dseq_from_true", "dpos_from_true", "aligner", "class_label"}
ALIGNERS = ["mafft", "prank", "muscle", "baliphy"]

cons = pd.concat([pd.read_csv(f, dtype={"code1": str, "code": str}) for f in sorted(CACHE_DIR.glob("*.csv"))])
SUBCOLS = [c for c in cons.columns if c.endswith("_sub100")]
fams = set(cons.code1)
print(f"{len(fams)} families, {len(cons)} MSAs with consistency scores", flush=True)


def load(path):
    parts = [c[c.code1.isin(fams)] for c in pd.read_csv(path, chunksize=100_000, dtype={"code1": str, "code": str})]
    return pd.concat(parts)


D = load(D_CSV)
E = load(E_CSV) if DATASET == "orthomam" else D[["code1", "code"]].copy()   # BAliBASE: no pair counts yet -> no Model E
FD = [c for c in D.columns if c not in NOT_FEAT]
FE = [c for c in E.columns if c not in NOT_FEAT]
df = D.merge(cons, on=["code1", "code", "aligner"])
df = df.merge(E[["code1", "code"] + [c for c in FE if c not in FD]], on=["code1", "code"])
print(f"merged {len(df)} MSAs; Model D {len(FD)} features, Model E {len(FE)} features", flush=True)
keys = [df.code1, df.aligner]
gid = df.groupby(keys).ngroup().to_numpy()


def group_rank(cols):
    """rank-scale inside family x aligner to [0, 1] (like Model 2's rank scaler)"""
    r = df.groupby(keys)[cols].rank()
    n = df.groupby(keys)[cols[0]].transform("size").to_numpy()[:, None]
    return ((r.to_numpy() - 1) / np.maximum(n - 1, 1)).astype(np.float32)


acc = -df[Y].to_numpy()


def within_rho(score, mask):
    d = pd.DataFrame({"g": gid[mask], "s": score, "y": acc[mask]})
    return d.groupby("g")[["s", "y"]].apply(lambda x: x["s"].rank().corr(x["y"].rank())).mean()


rows = {}
for c, sign in [(c, 1) for c in CONS] + [(SOP, 1), (SOFT, 1)]:
    for al in ALIGNERS:
        m = (df.aligner == al).to_numpy()
        rows[(f"single: {c}", al)] = within_rho(sign * df[c].to_numpy()[m], m)
single = pd.Series(rows).unstack()[ALIGNERS]

# --- pick-the-best inside each aligner: % batches where the MSA picked by the score is closer to the true MSA
#     than the SoP pick of the same aligner (paper metric restricted to one aligner)
pick_rows = {}
for c in CONS + [SOFT]:
    for al in ALIGNERS:
        wins = []
        for _, g in df[df.aligner == al].groupby("code1"):
            y = g[Y].to_numpy()
            wins.append(y[g[c].to_numpy().argmax()] < y[g[SOP].to_numpy().argmax()])
        pick_rows[(f"pick closer than SoP %: {c}", al)] = 100 * np.mean(wins)
picks = pd.Series(pick_rows).unstack()[ALIGNERS]

# --- stability: the score computed from only 100 alternatives vs from all ~400 (same MSAs)
stab_rows = {}
for c in CONS:
    sc = f"{c}_sub100"
    if sc not in df:
        continue
    for al in ALIGNERS:
        g = df[(df.aligner == al) & df[sc].notna()]
        if len(g) == 0:
            continue
        stab_rows[(f"stability rho(100 vs 400): {c}", al)] = g.groupby("code1")[[c, sc]].apply(
            lambda x: x[c].rank().corr(x[sc].rank())).mean()
        m = ((df.aligner == al) & df[sc].notna()).to_numpy()
        stab_rows[(f"ranking from 100 only: {c}", al)] = within_rho(df[sc].to_numpy()[m], m)
stab = pd.Series(stab_rows, dtype=float).unstack()[ALIGNERS] if stab_rows else pd.DataFrame()

X_D, X_C = group_rank(FD), group_rank(CONS)
X_E = group_rank(FE) if DATASET == "orthomam" else X_D   # unused for BAliBASE
y_r = group_rank([Y])[:, 0]
SETS = {"Model D (153)": X_D, "Model D + consistency": np.hstack([X_D, X_C]),
        "Model E (372)": X_E, "Model E + consistency": np.hstack([X_E, X_C]), "consistency only (3)": X_C}
if DATASET != "orthomam":
    SETS = {k: v for k, v in SETS.items() if "Model E" not in k}
famarr = df.code1.to_numpy()
res = {}
for name, X in SETS.items():
    for al in ALIGNERS:
        m = (df.aligner == al).to_numpy()
        Xm, ym, fm = X[m], y_r[m], famarr[m]
        pred = np.zeros(m.sum(), np.float32)
        for f in np.unique(fm):                                     # leave one family out
            te = fm == f
            pred[te] = Ridge(alpha=1.0).fit(Xm[~te], ym[~te]).predict(Xm[te])
        res[(f"Ridge: {name}", al)] = within_rho(-pred, m)          # low predicted d_seq rank = good
    print(f"  {name} done", flush=True)
lin = pd.Series(res).unstack()[ALIGNERS]
table = pd.concat([single, picks, stab, lin]).round(3)
table.to_csv(OUT / f"consistency_eval_{len(fams)}fams.csv")
pd.set_option("display.width", 200)
print(f"\n=== Ranking inside each aligner (mean Spearman with accuracy, {len(fams)} families; higher = better) ===")
print(table.to_string())

gc = OUT / "guidance_check.csv"
if gc.exists():
    g = pd.read_csv(gc, dtype={"code1": str}).dropna()
    print(f"\n=== Check vs GUIDANCE's own saved scores for the default MAFFT/PRANK MSA ({len(g)} family x aligner) ===")
    for a, b in [("guidance_res_pair", "ours_respair"), ("guidance_col", "ours_column")]:
        print(f"  {a:18s} vs {b:13s}: Pearson {g[a].corr(g[b]):.4f}, mean |diff| {(g[a] - g[b]).abs().mean():.4f}")
