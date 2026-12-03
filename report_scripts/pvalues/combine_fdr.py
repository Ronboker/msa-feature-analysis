"""Combine network_pvalues.csv, other_pvalues.csv and ridge_pvalues.csv; Benjamini-Hochberg FDR over all tests.
Writes all_pvalues_fdr.csv."""
import os, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__))
n = pd.read_csv(f"{H}/network_pvalues.csv"); n["section"] = n.comparison.str.split(":").str[0]
n["test"] = n.comparison + " | " + n.metric
n["statistic"] = n.apply(lambda r: f"{r.base_mean:.4f} -> {r.new_mean:.4f} (diff {r['diff']:+.4f}), t={r.t:.2f}", axis=1)
n["n"] = n.n_seeds; n["note"] = "paired t over seeds"
o = pd.read_csv(f"{H}/other_pvalues.csv")
r = pd.read_csv(f"{H}/ridge_pvalues.csv"); r["section"] = "4.3 Ridge"; r["test"] = r.comparison
r["statistic"] = r.apply(lambda x: f"{x.mean_a:.4f} -> {x.mean_b:.4f} (diff {x['diff']:+.4f})", axis=1); r["n"] = r.n_families; r["note"] = "Wilcoxon over families"
a = pd.concat([d[["section", "test", "statistic", "p", "n", "note"]] for d in (n, o, r)], ignore_index=True)
m = a.p.notna(); p = a.loc[m, "p"].values; k = len(p); order = np.argsort(p)
q = np.empty(k); q[order] = np.minimum.accumulate((p[order] * k / np.arange(1, k + 1))[::-1])[::-1]
a.loc[m, "q_BH"] = np.minimum(q, 1)
a["significant_FDR5"] = a.q_BH < 0.05
a.to_csv(f"{H}/all_pvalues_fdr.csv", index=False)
print(f"{k} tests, BH FDR over all; significant at q<0.05: {int((a.q_BH < 0.05).sum())}")
# largest p still significant -> the threshold
print("largest p with q<0.05:", a.loc[a.q_BH < 0.05, "p"].max())
