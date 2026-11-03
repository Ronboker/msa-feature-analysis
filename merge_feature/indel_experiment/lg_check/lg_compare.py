"""Task 1: compare the Ridge-learned pair weights (analysis/03_linear_models/learned_matrix.csv) with
LG log-odds (the simulator's model), BLOSUM62 and PAM250. No training, no server."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from Bio.Align import substitution_matrices as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lg_matrix import logodds, as_dict, ORDER
LEARNED = sys.argv[1] if len(sys.argv) > 1 else "../../../../analysis/03_linear_models/learned_matrix.csv"
L = pd.read_csv(LEARNED, index_col=0)
keys = [(a, b) for i, a in enumerate(ORDER) for b in ORDER[i:]]          # 210 = 20 diag + 190 off
off = [k for k in keys if k[0] != k[1]]
lv = lambda ks: np.array([L.loc[a, b] for a, b in ks])
B, P = sm.load("BLOSUM62"), sm.load("PAM250")
mats = {"BLOSUM62": lambda a, b: B[a][b], "PAM250": lambda a, b: P[a][b]}
rows = []
def add(name, f):
    for sub, ks in (("all 210", keys), ("off-diagonal 190", off)):
        v = np.array([f(a, b) for a, b in ks])
        rows.append(dict(matrix=name, entries=sub, pearson=pearsonr(lv(ks), v)[0], spearman=spearmanr(lv(ks), v)[0]))
for n, f in mats.items(): add(n, f)
for alpha in (None, 0.5, 1.0):
    for t in (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        d = as_dict(logodds(t, alpha)[0]); add(f"LG t={t}" + ("" if alpha is None else f" +G a={alpha}"), lambda a, b, d=d: d[(a, b)])
res = pd.DataFrame(rows)
# reference: how similar BLOSUM62 itself is to LG (t=1)
d1 = as_dict(logodds(1.0)[0])
ref = pearsonr([B[a][b] for a, b in keys], [d1[k] for k in keys])[0]
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
out = res.pivot(index="matrix", columns="entries", values=["pearson", "spearman"]).round(3)
print(out.sort_values(("pearson", "off-diagonal 190"), ascending=False))
print(f"\nreference: BLOSUM62 vs LG(t=1) Pearson over 210 = {ref:.3f}")
os.makedirs("results", exist_ok=True); res.to_csv("results/learned_vs_matrices.csv", index=False)
