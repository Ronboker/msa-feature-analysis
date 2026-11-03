"""Does the model use which residue faces a gap? (report 4.4.5)

B_total = Model B with the 20 residue-gap counts (-_a ... -_y) merged into one column res_gap_total (their sum);
the gap-gap count (-_-) and everything else unchanged. Same number of gaps, but the residue type is hidden.
Builds csv/Model_B_total.csv and csv/balibase/BAliBASE_Model_B_total.csv (a table that already exists is skipped).

Usage: python build_b_total.py [sim|emp]
"""
import os
import sys

import pandas as pd

G = [f"-_{a}" for a in "acdefghiklmnpqrstvwy"]
JOBS = {"sim": ("../../../csv/Model_B.csv", "../../../csv/Model_B_total.csv"),
        "emp": ("../../../csv/balibase/BAliBASE_Model_B.csv", "../../../csv/balibase/BAliBASE_Model_B_total.csv")}

for k in (sys.argv[1:] or JOBS):
    src, dst = JOBS[k]
    if os.path.exists(dst):
        print(dst, "exists - skipped")
        continue
    tmp = dst + ".tmp"
    n = 0
    for i, ch in enumerate(pd.read_csv(src, chunksize=50_000, engine="c", dtype={"code1": str, "code": str})):
        assert all(g in ch.columns for g in G)
        pos = list(ch.columns).index(G[0])
        tot = ch[G].sum(axis=1)
        ch = ch.drop(columns=G)
        ch.insert(pos, "res_gap_total", tot)
        ch.to_csv(tmp, mode="w" if i == 0 else "a", header=(i == 0), index=False)
        n += len(ch)
    os.replace(tmp, dst)
    print(f"{dst}: {n} rows, {ch.shape[1]} columns")
