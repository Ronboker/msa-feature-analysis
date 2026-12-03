"""
Model A with the 231 pair-count features replaced by amino-acid GROUP features (Ron's idea, 2026-10-15).

For a grouping (e.g. hydrophobic vs polar), every aa pair a_b is added to the feature of its group pair
(e.g. "grp_hydrophobic_polar"), every gap pair -_a to the feature of a's group ("grp_gap_hydrophobic"),
and "-_-" is kept as is. Values stay RAW COUNTS (sums of Model A's counts), exactly like Model A,
so the only change versus Model A is the grouping. All other columns are copied unchanged.

Linear check first (ridge_matrix/aa_groups_test.py): Dayhoff 0.857, hydrophobic/polar 0.857 vs all pairs 0.861.

Usage: python build_aa_groups_A.py hp|dayhoff     (resumable: re-run to continue if it pauses)
Model_A.csv is only read, never written.
"""
import os, sys, time
import pandas as pd

SRC = "../Model_A.csv"
CHUNK = 50_000
GROUPINGS = {
    "hp": {"hydrophobic": "AVILMFWYC", "polar": "GPSTNQDEKRH"},
    "dayhoff": {"small": "AGPST", "acid_amide": "DENQ", "basic": "HKR",
                "hydrophobic": "ILMV", "aromatic": "FWY", "cys": "C"},
}

def plan(groups, header):
    g_of = {a.lower(): g for g, s in groups.items() for a in s}
    names = list(groups)
    pairs = [c for c in header if len(c) == 3 and c[1] == "_"]
    feats = {}
    for i, g1 in enumerate(names):
        for g2 in names[i:]:
            feats[f"grp_{g1}_{g2}"] = [c for c in pairs if "-" not in c and sorted([g_of[c[0]], g_of[c[2]]]) == sorted([g1, g2])]
    for g in names:
        feats[f"grp_gap_{g}"] = [c for c in pairs if c != "-_-" and "-" in c and g_of[c.replace("-", "").replace("_", "")] == g]
    feats["-_-"] = ["-_-"]
    used = [c for v in feats.values() for c in v]
    assert sorted(used) == sorted(pairs) and len(used) == 231, (len(used), len(pairs))
    keep = [c for c in header if c not in pairs]
    return keep, feats

def build(kind, budget=140):
    t0 = time.time()
    header = list(pd.read_csv(SRC, nrows=0).columns)
    keep, feats = plan(GROUPINGS[kind], header)
    out = f"Model_A_{kind}.csv"; prog = out.replace(".csv", ".progress")
    done = int(open(prog).read()) if os.path.exists(prog) else 0
    if done == -1:
        print("already complete"); return
    for ch in pd.read_csv(SRC, chunksize=CHUNK, dtype={"code1": str, "code": str},
                          skiprows=range(1, done * CHUNK + 1)):
        res = ch[keep].copy()
        for name, members in feats.items():
            res[name] = ch[members].sum(axis=1)
        res.to_csv(out, mode="w" if done == 0 else "a", header=done == 0, index=False)
        done += 1; open(prog, "w").write(str(done))
        if time.time() - t0 > budget:
            print(f"paused after {done} chunks - run again"); return
    open(prog, "w").write("-1")
    n_feat = res.shape[1] - 6
    print(f"{out}: complete, {res.shape[1]} columns = 6 key/label + {n_feat} features ({len(feats)} group features)")

if __name__ == "__main__":
    build(sys.argv[1])
