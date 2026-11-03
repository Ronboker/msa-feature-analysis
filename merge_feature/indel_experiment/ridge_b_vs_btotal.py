"""Ridge on B vs B_total (report 4.4.5, the linear test before the network).

B_total = B with the 20 residue-gap counts merged into one total (which residue faces the gap is hidden).
Features and d_seq are rank-scaled within each family (as Model 2 sees them); 5-fold cross-validation over
families (same folds for both sets); score = within-family Spearman(prediction, d_seq) on the held-out families.
Also within family x aligner. Paired by family: mean difference, family bootstrap 95% CI, % families where B
is better.

Usage: python ridge_b_vs_btotal.py emp|sim
Writes results/gap_pairs/ridge_b_vs_btotal_<emp|sim>.txt
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

which = sys.argv[1]
F = {"emp": ("../../../csv/balibase/BAliBASE_Model_B.csv", "../../../csv/balibase/BAliBASE_Model_B_total.csv"),
     "sim": ("../../../csv/Model_B.csv", "../../../csv/Model_B_total.csv")}[which]
META = {"code1", "code", "aligner", "ssp_from_true", "dseq_from_true", "dpos_from_true"}


def load(f):
    """the table, rank-scaled within each family: (meta columns, X, y, feature names)"""
    d = pd.read_csv(f, engine="c", dtype={"code1": str, "code": str})
    X = [c for c in d.columns if c not in META and pd.api.types.is_numeric_dtype(d[c])]
    R = d.groupby("code1")[X + ["dseq_from_true"]].rank(pct=True).fillna(0.5)
    return d[["code1", "aligner", "dseq_from_true"]], R[X].to_numpy(np.float32), R["dseq_from_true"].to_numpy(), X


def spearman_if_varies(g):
    return spearmanr(g.p, g.dseq_from_true)[0] if g.dseq_from_true.nunique() > 2 else np.nan


out = []
scores = {}
for name, f in zip(["B", "B_total"], F):
    meta, X, y, cols = load(f)
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, meta.code1):
        pred[te] = Ridge(alpha=1.0).fit(X[tr], y[tr]).predict(X[te])
    meta = meta.assign(p=pred)
    fam = meta.groupby("code1").apply(lambda g: spearmanr(g.p, g.dseq_from_true)[0])
    fa = meta.groupby(["code1", "aligner"]).apply(spearman_if_varies)
    scores[name] = (fam, fa)
    out.append(f"{name}: {len(cols)} features; within-family Spearman {fam.mean():.4f}; "
               f"within family x aligner {fa.mean():.4f}")

rng = np.random.default_rng(0)
for lvl, i in [("within family", 0), ("within family x aligner", 1)]:
    a, b = scores["B"][i], scores["B_total"][i]
    d = (a - b).dropna()
    if i == 1:
        d = d.groupby(level=0).mean()   # one value per family
    boot = [d.iloc[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    out.append(f"B - B_total, {lvl}: {d.mean():+.4f}  "
               f"95% CI [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]  "
               f"B better in {100 * (d > 0).mean():.0f}% of {len(d)} families")
for al in sorted(scores["B"][1].index.get_level_values(1).unique()):
    a = scores["B"][1].xs(al, level=1)
    b = scores["B_total"][1].xs(al, level=1)
    out.append(f"   {al:8s} B {a.mean():.4f}  B_total {b.mean():.4f}  diff {(a - b).mean():+.4f}")
txt = f"== {which}: Ridge (alpha 1), 5-fold by family, rank-scaled within family\n" + "\n".join(out)
open(f"results/gap_pairs/ridge_b_vs_btotal_{which}.txt", "w").write(txt + "\n")
print(txt)
