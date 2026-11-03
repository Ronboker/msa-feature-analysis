"""Feature correlation and clustering on all families (report 4.1.1 and 4.1.2). Reads existing tables only.

Option 1 (for Model 1): Pearson over all MSAs of all families (pooled).
Option 2 (for Model 2): features rank-scaled within each family (as Model 2 does), then Pearson
          over all MSAs = within-family relationship only. Features constant inside every family drop out.
Clustering as in the original paper: distance 1-|r|, average linkage, cut at 0.3 (|r| > 0.7).
The clusters are compared (adjusted Rand) with the original 41 clusters of the paper (one family, 23410).

Usage: python cluster_check.py orthomam|balibase
Writes clusters_<ds>_<option>.csv, corr_<ds>_<option>.csv, summary_<ds>_<option>.txt
"""
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score

ds = sys.argv[1]
SRC = f"../../../../csv/the data/{ds}_features_w_aligner_090426.csv"
DROP = {"code", "code1", "ssp_from_true", "dseq_from_true", "dpos_from_true", "aligner"}

header = pd.read_csv(SRC, nrows=0).columns
feats = [c for c in header if c not in DROP]
df = pd.read_csv(SRC, usecols=feats + ["code1"], dtype={f: np.float32 for f in feats} | {"code1": str})
print(ds, len(df), "rows", df.code1.nunique(), "families", len(feats), "features", flush=True)
orig = pd.read_csv("../../../results/01_eda_overlap_aligner/cluster_assignments_full.csv")
orig = orig.set_index("feature_name")["cluster_id"]


def run(X, tag):
    sd = X.std()
    const = list(sd[sd <= 1e-12].index)
    X = X.drop(columns=const)
    C = np.corrcoef(X.fillna(0).values.T)
    C = np.nan_to_num(C)
    n = C.shape[0]
    iu = np.triu_indices(n, 1)
    a = np.abs(C[iu])
    D = 1 - np.abs(C)
    np.fill_diagonal(D, 0)
    D = np.clip((D + D.T) / 2, 0, 1)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=0.3, criterion="distance")
    cl = pd.Series(lab, index=X.columns, name="cluster")
    sizes = cl.value_counts()
    common = [f for f in cl.index if f in orig.index]
    ari = adjusted_rand_score(orig[common], cl[common])
    out = [f"== {ds} {tag}",
           f"features used {n}; constant (dropped) {len(const)}: {const}",
           f"pairs {len(a)}: |r|>=0.7 {int((a >= .7).sum())}, >=0.8 {int((a >= .8).sum())}, "
           f">=0.95 {int((a >= .95).sum())}, =1 {int((a >= .9999).sum())}",
           f"clusters {cl.nunique()}; singletons {int((sizes == 1).sum())}; sizes {sorted(sizes.tolist(), reverse=True)[:12]}",
           f"adjusted Rand vs original 41 clusters (family 23410): {ari:.3f}"]
    for k in sizes.index[:10]:
        m = list(cl[cl == k].index)
        nsop = sum(f.startswith('sp_') for f in m)
        out.append(f"  size {len(m)} (SoP {nsop}): {m[:10]}{' ...' if len(m) > 10 else ''}")
    print("\n".join(out), flush=True)
    cl.to_csv(f"clusters_{ds}_{tag}.csv")
    pd.DataFrame(C, index=X.columns, columns=X.columns).round(4).to_csv(f"corr_{ds}_{tag}.csv")
    open(f"summary_{ds}_{tag}.txt", "w").write("\n".join(out) + "\n")


X = df[feats]
run(X, "opt1_pooled_model1")
g = df.groupby("code1")
n = g[feats[0]].transform("size").to_numpy(np.float32)[:, None]
# Model 2 scaling (r-1)/(n-1); a feature constant in a family -> 0.5
R = (g[feats].rank(method="average") - 1) / np.maximum(n - 1, 1)
run(R.astype("float32"), "opt2_withinfamily_model2")
