"""Same as gap_pair_composition.py, but within family x aligner (removes the aligner effect).

Usage: python gap_pair_composition_wa.py
Writes results/gap_pairs/gap_pair_composition_within_aligner.txt
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

AA = list("acdefghiklmnpqrstvwy")
G = [f"-_{a}" for a in AA]
HYD = set("ilvfmwcya")
LOOP = set("gpsnd")
FILES = {"empirical (BAliBASE)": "../../../csv/balibase/BAliBASE_Model_B.csv",
         "simulated (OrthoMaM)": "../../../csv/Model_B.csv"}


def group_of(a):
    return "hydrophobic" if a in HYD else "loop" if a in LOOP else "other"


out = []
for name, f in FILES.items():
    d = pd.concat(pd.read_csv(f, usecols=["code1", "aligner", "dseq_from_true"] + G, chunksize=100_000, engine="c"))
    tot = d[G].sum(axis=1).replace(0, np.nan)
    res = {a: [] for a in AA}
    for _, fam in d.groupby(["code1", "aligner"]):
        y = fam["dseq_from_true"]
        if len(fam) < 20 or y.nunique() < 3:
            continue
        for a, g in zip(AA, G):
            x = fam[g] / tot[fam.index]
            if x.nunique() > 2:
                res[a].append(spearmanr(x, y)[0])
    # (residue, mean rho, % groups with rho > 0, number of groups), best first
    t = sorted(((a, np.nanmean(v), 100 * np.nanmean(np.array(v) > 0), len(v)) for a, v in res.items()),
               key=lambda z: -z[1])
    out.append(f"== {name}, within family x aligner")
    out += [f"  {a.upper()} {group_of(a):11s} rho {m:+.3f}  groups rho>0 {p:5.1f}% (n={n})" for a, m, p, n in t]
    gm = {k: np.mean([m for a, m, p, n in t if group_of(a) == k]) for k in ["hydrophobic", "loop", "other"]}
    out.append("  group means: " + ", ".join(f"{k} {v:+.3f}" for k, v in gm.items()))
    del d
open("results/gap_pairs/gap_pair_composition_within_aligner.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
