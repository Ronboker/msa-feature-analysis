"""
Model D (all 153 original features, incl. the 88 SoP features) + amino-acid GROUP pair counts.
Question: do aa-group features ADD anything on top of the SoP scores?

Group features are computed exactly as in build_aa_groups_A.py (raw counts summed from Model A's 231 pairs)
and appended to Model D's columns. Model_A.csv and Model_D.csv have the same rows in the same order
(checked per chunk: code1 + code must match). Both inputs are only read, never written.

Usage: python build_aa_groups_D.py hp|dayhoff     (resumable: re-run to continue if it pauses)
"""
import os, sys, time
import pandas as pd
from build_aa_groups_A import GROUPINGS, plan

SRC_A, SRC_D, CHUNK = "../Model_A.csv", "../Model_D.csv", 50_000

def build(kind, budget=140):
    t0 = time.time()
    _, feats = plan(GROUPINGS[kind], list(pd.read_csv(SRC_A, nrows=0).columns))
    out = f"Model_D_{kind}.csv"; prog = out.replace(".csv", ".progress")
    done = int(open(prog).read()) if os.path.exists(prog) else 0
    if done == -1:
        print("already complete"); return
    skip = range(1, done * CHUNK + 1)
    ra = pd.read_csv(SRC_A, chunksize=CHUNK, dtype={"code1": str, "code": str}, skiprows=skip)
    rd = pd.read_csv(SRC_D, chunksize=CHUNK, dtype={"code1": str, "code": str}, skiprows=skip)
    for ca, cd in zip(ra, rd):
        assert (ca[["code1", "code"]].values == cd[["code1", "code"]].values).all(), f"row mismatch in chunk {done}"
        res = cd.copy()
        for name, members in feats.items():
            res[name] = ca[members].sum(axis=1).values
        res.to_csv(out, mode="w" if done == 0 else "a", header=done == 0, index=False)
        done += 1; open(prog, "w").write(str(done))
        if time.time() - t0 > budget:
            print(f"paused after {done} chunks - run again"); return
    open(prog, "w").write("-1")
    print(f"{out}: complete, {res.shape[1]} columns (Model D + {len(feats)} group features)")

if __name__ == "__main__":
    build(sys.argv[1])
