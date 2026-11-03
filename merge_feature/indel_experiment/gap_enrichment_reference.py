"""31 Oct, test 3 (biology, no model): in the TRUE BAliBASE reference alignments (structure-based), which residues face a gap?
Reads the reference XML files (read-only): sp_alternative/family_seq/{RV100,bb3_release/*}/<code>.xml (<seq-data>)
(after setup.sh, sp_alternative -> sp_alternative_fixed),
only for the 294 families we use. Terminal gaps (before a sequence starts / after it ends) are ignored: they are missing ends,
not indels. In every column: g = internal gaps, c_x = residues x  ->  x-gap pairs = c_x * g.
Enrichment_x = (share of x among residue-gap pairs) / (share of x among all residues). >1 = gaps face x more than expected.
Prediction (indels sit in surface loops): G P S N D (and K E) > 1; I V L F W C (core) < 1.
-> results/gap_pairs/gap_enrichment_reference.csv/.txt"""
import glob, os, re, numpy as np, pandas as pd
AA = "ACDEFGHIKLMNPQRSTVWY"; idx = {a: i for i, a in enumerate(AA)}
HYD = set("ILVFMWCYA"); LOOP = set("GPSND")
codes = set(pd.read_csv("../../../csv/balibase/BAliBASE_Model_B.csv", usecols=["code1"]).code1.unique())
base = "../../sp_alternative/family_seq"
files = {}
for f in glob.glob(f"{base}/RV100/*.xml") + glob.glob(f"{base}/bb3_release/*/*.xml"):
    c = os.path.basename(f)[:-4]
    if c in codes and c not in files: files[c] = f
rows = []
for c, f in sorted(files.items()):
    seqs = [s.strip().upper().replace(".", "-") for s in re.findall(r"<seq-data>(.*?)</seq-data>", open(f).read(), re.S)]
    seqs = ["".join(s.split()) for s in seqs]
    L = max(map(len, seqs)); M = np.array([list(s.ljust(L, "-")) for s in seqs])
    res = np.isin(M, list(AA)); gap = (M == "-")
    first = res.argmax(1); last = L - 1 - res[:, ::-1].argmax(1)
    cols = np.arange(L); inside = (cols[None, :] >= first[:, None]) & (cols[None, :] <= last[:, None])
    g = (gap & inside).sum(0)                                   # internal gaps per column
    pair = np.zeros(20); comp = np.zeros(20)
    for a in AA:
        cx = (M == a).sum(0); pair[idx[a]] = (cx * g).sum(); comp[idx[a]] = cx.sum()
    if pair.sum() == 0: continue
    rows.append(dict(code1=c, n_seq=len(seqs), **{a: (pair[idx[a]] / pair.sum()) / (comp[idx[a]] / comp.sum()) if comp[idx[a]] else np.nan for a in AA}))
d = pd.DataFrame(rows); d.to_csv("results/gap_pairs/gap_enrichment_reference.csv", index=False)
out = [f"TRUE BAliBASE references: {len(d)} of {len(codes)} families found. Enrichment of residue X facing an internal gap (1 = as expected by composition)."]
t = sorted(((a, np.nanmedian(d[a]), 100 * np.nanmean(d[a] > 1)) for a in AA), key=lambda z: -z[1])
out += [f"  {a} {'core/hydrophobic' if a in HYD else 'loop' if a in LOOP else 'other':16s} median {m:.2f}   families >1: {p:5.1f}%" for a, m, p in t]
for k, s in [("core/hydrophobic", HYD), ("loop", LOOP)]:
    out.append(f"  {k}: median of family means {np.nanmedian(d[list(s)].mean(1)):.2f}")
open("results/gap_pairs/gap_enrichment_reference.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
