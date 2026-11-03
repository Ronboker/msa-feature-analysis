"""31 Oct: which residues facing a gap signal a bad MSA? (test of the 'indels avoid the hydrophobic core' idea)
Read-only on the CSVs. For every MSA: share_x = (-_x) / sum_y (-_y)  = fraction of residue-gap pairs that involve residue x.
Within each family, Spearman(share_x, d_seq); mean over families (+ fraction of families with rho>0).
Done for BAliBASE (empirical, structure-based) and OrthoMaM (simulated with INDELible, where indels ignore the residue type).
Hypothesis: on empirical data, gaps facing hydrophobic residues (I L V F M W C Y A) -> rho > 0 (worse MSA),
gaps facing loop residues (G P S N D) -> rho < 0; on simulated data much weaker.
Usage: python gap_pair_composition.py  -> results/gap_pairs/gap_pair_composition.csv/.txt"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
AA = list("acdefghiklmnpqrstvwy"); G = [f"-_{a}" for a in AA]
HYD = set("ilvfmwcya"); LOOP = set("gpsnd")
FILES = {"empirical (BAliBASE)": "../../../csv/balibase/BAliBASE_Model_B.csv", "simulated (OrthoMaM)": "../../../csv/Model_B.csv"}
rows = []
for name, f in FILES.items():
    d = pd.concat(pd.read_csv(f, usecols=["code1", "dseq_from_true"] + G, chunksize=100_000, engine="c"))
    tot = d[G].sum(axis=1).replace(0, np.nan)
    for a, g in zip(AA, G): d["s_" + a] = d[g] / tot
    for a in AA:
        rs = []
        for _, fam in d.groupby("code1"):
            x, y = fam["s_" + a], fam["dseq_from_true"]
            ok = x.notna()
            if ok.sum() > 10 and x[ok].nunique() > 1 and y[ok].nunique() > 1:
                rs.append(spearmanr(x[ok], y[ok])[0])
        rs = np.array(rs)
        rows.append(dict(data=name, residue=a.upper(), group="hydrophobic" if a in HYD else "loop" if a in LOOP else "other",
                         mean_rho=np.nanmean(rs), pct_fam_pos=100 * np.nanmean(rs > 0), n_fam=len(rs)))
    del d
r = pd.DataFrame(rows); r.to_csv("results/gap_pairs/gap_pair_composition.csv", index=False)
out = []
for name in FILES:
    t = r[r.data == name].sort_values("mean_rho", ascending=False)
    out.append(f"== {name}: within-family Spearman(share of gap pairs facing residue X, d_seq); >0 = more such gaps -> worse MSA")
    out += [f"  {x.residue}  {x.group:11s} rho {x.mean_rho:+.3f}  families with rho>0: {x.pct_fam_pos:5.1f}%  (n={x.n_fam})" for x in t.itertuples()]
    gm = t.groupby("group").mean_rho.mean()
    out.append("  group means: " + ", ".join(f"{k} {v:+.3f}" for k, v in gm.items()))
open("results/gap_pairs/gap_pair_composition.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
