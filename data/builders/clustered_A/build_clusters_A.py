"""
Cluster Model_A's 300 features by correlation and build two reduced feature tables.
Same method as msa-feature-analysis/analysis/02_feature_reduction/feature_reduction_pipeline.py:
average-linkage hierarchical clustering on distance 1-|r|, cut at |r| >= 0.80.
Label-free: the labels (*_from_true) are never used to build clusters, so no label leakage.

Step 1 (python build_clusters_A.py cluster): cluster map + per-feature mean/std  -> cluster_map.csv, stats.npz
Step 2 (python build_clusters_A.py write mean|rep): write the reduced CSV in chunks
  mean -> Model_A_cluster_mean.csv : one column per cluster = average of its z-scored features
          (features negatively correlated with the cluster representative are sign-flipped first)
  rep  -> Model_A_cluster_rep.csv  : one column per cluster = its representative feature (raw values),
          representative = member with highest mean |r| to the other members (label-free)
Pair-count columns are converted to per-MSA frequencies (count / total pairs) before clustering and in the output.
Model_A.csv itself is only read, never written.
"""
import sys, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

SRC = "../Model_A.csv"
KEYS = ["code1", "code", "aligner", "ssp_from_true", "dseq_from_true", "dpos_from_true"]
THR = 0.80
CHUNK = 50_000
# the training pipeline (dl_model preprocess._balance) needs the raw column "taxa_num" by name,
# so it is never merged into a cluster and keeps its original name
PROTECTED = ["taxa_num"]

header = list(pd.read_csv(SRC, nrows=0).columns)
FEATS = [c for c in header if c not in KEYS]
PAIRS = [c for c in FEATS if len(c) == 3 and c[1] == "_"]

def to_freq(df):
    """raw pair counts scale with MSA size ((N choose 2) x L), so every pair count correlates with size.
    Use frequencies (count / total pairs in the MSA) instead, like ridge_matrix.py does."""
    tot = df[PAIRS].sum(axis=1).replace(0, np.nan)
    df[PAIRS] = df[PAIRS].div(tot, axis=0).astype("float32")
    return df

def cluster():
    sums = np.zeros(len(FEATS)); sq = np.zeros(len(FEATS)); n = 0; sample = []
    rng = np.random.default_rng(0)
    for ch in pd.read_csv(SRC, usecols=FEATS, dtype="float32", chunksize=CHUNK):
        ch = to_freq(ch)
        a = ch[FEATS].to_numpy(dtype="float64")
        sums += np.nansum(a, 0); sq += np.nansum(a * a, 0); n += len(a)
        sample.append(a[rng.random(len(a)) < 0.2])
    mean = sums / n; std = np.sqrt(np.maximum(sq / n - mean ** 2, 0))
    S = np.vstack(sample)
    corr = pd.DataFrame(S, columns=FEATS).corr().to_numpy()
    corr = np.nan_to_num(corr, nan=0.0); np.fill_diagonal(corr, 1.0)
    dist = np.clip(1 - np.abs(corr), 0, None); np.fill_diagonal(dist, 0)
    for f in PROTECTED:                      # cut protected features out of every cluster
        i = FEATS.index(f); dist[i, :] = dist[:, i] = 1.0; dist[i, i] = 0.0
    lab = fcluster(linkage(squareform(dist, checks=False), "average"), t=1 - THR, criterion="distance")
    rows = []
    for cid in np.unique(lab):
        idx = np.where(lab == cid)[0]
        sub = np.abs(corr[np.ix_(idx, idx)])
        score = (sub.sum(1) - 1) / max(len(idx) - 1, 1)
        rep = idx[np.argmax(score)] if len(idx) > 1 else idx[0]
        for i in idx:
            rows.append(dict(cluster_id=int(cid), feature=FEATS[i], n_members=len(idx),
                             is_rep=bool(i == rep), representative=FEATS[rep],
                             sign_vs_rep=int(np.sign(corr[i, rep]) or 1),
                             corr_with_rep=round(float(corr[i, rep]), 4)))
    cm = pd.DataFrame(rows).sort_values(["n_members", "cluster_id"], ascending=[False, True])
    cm.to_csv("cluster_map.csv", index=False)
    np.savez("stats.npz", feats=np.array(FEATS), mean=mean, std=std, n=n)
    print(f"rows={n:,}  features={len(FEATS)}  clusters={lab.max()}  singletons={(cm.n_members==1).sum()}")

def write(kind, budget=140):
    """Resumable: each call processes chunks for ~budget seconds, then stops; re-run to continue.
    Progress (chunks done) is stored in Model_A_cluster_{kind}.progress."""
    import os, time
    t0 = time.time()
    cm = pd.read_csv("cluster_map.csv"); st = np.load("stats.npz")
    mu = dict(zip(st["feats"], st["mean"])); sd = dict(zip(st["feats"], st["std"]))
    groups = list(cm.groupby("cluster_id"))
    out = f"Model_A_cluster_{kind}.csv"; prog = out.replace(".csv", ".progress")
    done = int(open(prog).read()) if os.path.exists(prog) else 0
    if done == -1:
        print("already complete"); return
    reader = pd.read_csv(SRC, chunksize=CHUNK, dtype={"code1": str, "code": str},
                         skiprows=range(1, done * CHUNK + 1))
    for ch in reader:
        ch = to_freq(ch)
        cols = {k: ch[k] for k in KEYS}
        for cid, g in groups:
            rep = g.representative.iloc[0]
            # singletons and representatives keep their original feature name; cluster means get a prefix
            name = rep if (kind == "rep" or len(g) == 1) else f"mean{cid:03d}_{rep}"
            if kind == "rep" or len(g) == 1:
                cols[name] = ch[rep].astype("float32")
            else:
                z = [sg * (ch[f] - mu[f]) / (sd[f] if sd[f] > 0 else 1.0)
                     for f, sg in zip(g.feature, g.sign_vs_rep)]
                cols[name] = (sum(z) / len(z)).astype("float32")
        res = pd.DataFrame(cols)
        res.to_csv(out, mode="w" if done == 0 else "a", header=done == 0, index=False, float_format="%.6g")
        done += 1; open(prog, "w").write(str(done))
        if time.time() - t0 > budget:
            print(f"paused after {done} chunks ({done*CHUNK:,} rows) - run again to continue"); return
    open(prog, "w").write("-1")
    print(f"{out}: complete, {res.shape[1]} columns ({res.shape[1]-len(KEYS)} features)")

if __name__ == "__main__":
    cluster() if sys.argv[1] == "cluster" else write(sys.argv[2])
