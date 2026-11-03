"""
Amino-acid group test (report 4.3.1): if the 210 aa-pair frequencies are summed into pairs of amino-acid
groups (by charge, chemistry, ...), how much ranking power is kept?

Each grouping -> features = group-pair frequencies + gap-vs-group frequencies + "-_-" + sp_go/sp_ge.
Summing columns is linear, so summing the already per-family-demeaned frequencies is exact.
Same data, demeaning and 5 family folds as ridge_matrix.py (ridge_common.py).

Usage: python aa_groups_test.py [merged_features_ordered.csv]
Output (in the current folder): aa_groups_results.txt
"""
import sys
import time

import numpy as np

from ridge_common import DEFAULT_SRC, PairData

SRC = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
d = PairData(SRC)
col, aa_pairs, gap_pairs, extra = d.col, d.aa_pairs, d.gap_pairs, d.extra

GROUPINGS = {
    "charge (5): +, -, polar, hydrophobic, special": {
        "positive": "KRH", "negative": "DE", "polar": "STNQ", "hydrophobic": "AVILMFWY", "special": "CGP"},
    "Dayhoff (6)": {
        "small": "AGPST", "acid_amide": "DENQ", "basic": "HKR", "hydrophobic": "ILMV", "aromatic": "FWY", "cys": "C"},
    "charge only (3): +, -, neutral": {
        "positive": "KRH", "negative": "DE", "neutral": "AVILMFWYSTNQCGP"},
    "hydrophobic vs polar (2)": {
        "hydrophobic": "AVILMFWYC", "polar": "GPSTNQDEKRH"},
}
global_gap = [c for c in gap_pairs if c == "-_-"]


def grouped_columns(groups):
    """{group-pair name: the aa-pair columns summed into it}, plus {gap|group: the gap columns}"""
    g_of = {a.lower(): g for g, s in groups.items() for a in s}
    names = list(groups)
    feats = {}
    for i, g1 in enumerate(names):
        for g2 in names[i:]:
            members = [c for c in aa_pairs if {g_of[c[0]], g_of[c[2]]} == {g1, g2}
                       and (g1 != g2 or g_of[c[0]] == g_of[c[2]] == g1)]
            feats[f"{g1}|{g2}"] = members
    for g in names:
        feats[f"gap|{g}"] = [c for c in gap_pairs if c != "-_-" and g_of[c.replace("-", "").replace("_", "")] == g]
    return feats


alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10]
lines = []


def report(name, n, a, r2, sp):
    s = f"{name:50s} n_feat={n:4d}  alpha={a:g}  CV R2={r2:.4f}  within-family Spearman={sp:.4f}"
    print(s, flush=True)
    lines.append(s)


a, r2, sp, _, _ = d.cv_eval([col[c] for c in aa_pairs + gap_pairs + extra], alphas)
report("full: 210 aa pairs + 21 gap pairs + go/ge", 233, a, r2, sp)
a, r2, sp, _, _ = d.cv_eval([col["same_aa"], col["diff_aa"]] + [col[c] for c in gap_pairs + extra], alphas)
report("identity (same/different aa) + 21 gap pairs + go/ge", 25, a, r2, sp)
a, r2, sp, _, _ = d.cv_eval([col[c] for c in gap_pairs + extra], alphas)
report("no substitution info: 21 gap pairs + go/ge", 23, a, r2, sp)

for gname, groups in GROUPINGS.items():
    feats = grouped_columns(groups)
    assert sum(len(v) for k, v in feats.items() if not k.startswith("gap|")) == 210, gname
    assert sum(len(v) for k, v in feats.items() if k.startswith("gap|")) == 20, gname
    # add the group columns to the matrix for this grouping only, then remove them again
    new = np.stack([d.M_all[:, [col[c] for c in mem]].sum(1) for mem in feats.values()], axis=1).astype("float32")
    start = d.M_all.shape[1]
    d.M_all = np.hstack([d.M_all, new])
    del new
    idx = list(range(start, d.M_all.shape[1])) + [col[c] for c in global_gap + extra]
    a, r2, sp, _, _ = d.cv_eval(idx, alphas)
    report(f"groups {gname}", len(idx), a, r2, sp)
    d.M_all = d.M_all[:, :start]

with open("aa_groups_results.txt", "w") as fh:
    fh.write("Amino-acid GROUP features vs full 210 pairs (Ridge, per-family demeaned, 5 family folds, label dseq_from_true)\n")
    for gname, groups in GROUPINGS.items():
        fh.write(f"  {gname}: " + ", ".join(f"{k}={v}" for k, v in groups.items()) + "\n")
    fh.write("\n" + "\n".join(lines) + "\n")
print(f"done [{time.time() - d.t0:.0f}s]")
