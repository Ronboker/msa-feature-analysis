"""Biology check without any model (report 4.4.5): in the true BAliBASE reference alignments (structure-based),
which residues face a gap?

Reads the reference XML files LAB1/sp_alternative/family_seq/{RV100,bb3_release/*}/<code>.xml (<seq-data>),
only for the 294 families we use. Terminal gaps (before a sequence starts / after it ends) are ignored: they are
missing ends, not indels. In every column: g = internal gaps, c_x = residues x, so x-gap pairs = c_x * g.
Enrichment_x = (share of x among residue-gap pairs) / (share of x among all residues). > 1 = gaps face x more
than expected.
Prediction (indels sit in surface loops): G P S N D (and K E) > 1; I V L F W C (core) < 1.

Usage: python gap_enrichment_reference.py
Writes results/gap_pairs/gap_enrichment_reference.csv and .txt
"""
import glob
import os
import re

import numpy as np
import pandas as pd

AA = "ACDEFGHIKLMNPQRSTVWY"
idx = {a: i for i, a in enumerate(AA)}
HYD = set("ILVFMWCYA")
LOOP = set("GPSND")
codes = set(pd.read_csv("../../../csv/balibase/BAliBASE_Model_B.csv", usecols=["code1"]).code1.unique())
base = next(b for b in ("../../../csv/balibase_reference", "../../sp_alternative/family_seq") if os.path.isdir(b))

files = {}
for f in glob.glob(f"{base}/RV100/*.xml") + glob.glob(f"{base}/bb3_release/*/*.xml"):
    c = os.path.basename(f)[:-4]
    if c in codes and c not in files:
        files[c] = f

rows = []
for c, f in sorted(files.items()):
    seqs = re.findall(r"<seq-data>(.*?)</seq-data>", open(f).read(), re.S)
    seqs = [s.strip().upper().replace(".", "-") for s in seqs]
    seqs = ["".join(s.split()) for s in seqs]
    L = max(map(len, seqs))
    M = np.array([list(s.ljust(L, "-")) for s in seqs])
    res = np.isin(M, list(AA))
    gap = (M == "-")
    first = res.argmax(1)
    last = L - 1 - res[:, ::-1].argmax(1)
    cols = np.arange(L)
    inside = (cols[None, :] >= first[:, None]) & (cols[None, :] <= last[:, None])
    g = (gap & inside).sum(0)   # internal gaps per column
    pair = np.zeros(20)
    comp = np.zeros(20)
    for a in AA:
        cx = (M == a).sum(0)
        pair[idx[a]] = (cx * g).sum()
        comp[idx[a]] = cx.sum()
    if pair.sum() == 0:
        continue
    enrichment = {a: (pair[idx[a]] / pair.sum()) / (comp[idx[a]] / comp.sum()) if comp[idx[a]] else np.nan
                  for a in AA}
    rows.append(dict(code1=c, n_seq=len(seqs), **enrichment))

d = pd.DataFrame(rows)
d.to_csv("results/gap_pairs/gap_enrichment_reference.csv", index=False)
out = [f"TRUE BAliBASE references: {len(d)} of {len(codes)} families found. "
       f"Enrichment of residue X facing an internal gap (1 = as expected by composition)."]
t = sorted(((a, np.nanmedian(d[a]), 100 * np.nanmean(d[a] > 1)) for a in AA), key=lambda z: -z[1])
for a, m, p in t:
    group = "core/hydrophobic" if a in HYD else "loop" if a in LOOP else "other"
    out.append(f"  {a} {group:16s} median {m:.2f}   families >1: {p:5.1f}%")
for k, s in [("core/hydrophobic", HYD), ("loop", LOOP)]:
    out.append(f"  {k}: median of family means {np.nanmedian(d[list(s)].mean(1)):.2f}")
open("results/gap_pairs/gap_enrichment_reference.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
