"""Equivalence tests (TOST) for the "no difference" results of the report.

"Not significant" alone does not show that two models are equal: too little data also gives it.
TOST at alpha = 0.05 asks instead whether the 90% confidence interval of the difference lies fully
inside a margin [-margin, +margin] that was fixed in advance:
  - d_seq of the chosen MSA: 3% of the base model's mean chosen d_seq,
  - success rate (closer than SoP): 5 points.
The interval comes from the same family bootstrap as family_bootstrap.py (2,000 resamples of the
test families, seeds paired). For every test it also prints the "bound" = the smallest margin
that would pass. D-NoSubSoP vs D is included to show the size of a real effect.

Usage: python equivalence_tests.py
Writes results/equivalence/equivalence_tests.txt and .csv
"""
import glob
import re

import numpy as np
import pandas as pd
from pathlib import Path

P = Path("results/paper_metrics")
B = 2000   # number of bootstrap resamples
PAIRS = [  # (label, base, new)
    ("Sim: E (12 -> 231 pairs) vs D", "model_d_hist", "model_d_subst2pairs_hist"),
    ("Sim: E-LearnedSoP vs D", "model_d_hist", "model_e_learned_hist"),
    ("Sim (scale): D-NoSubSoP vs D", "model_d", "model_d_nosubst"),
    ("Emp: D-NoSubSoP vs D", "balibase_d_hist", "balibase_d_m12_hist"),
    ("Emp: E vs D", "balibase_d_hist", "balibase_e_hist"),
    ("Emp: E_gap21 vs D", "balibase_d_hist", "balibase_e_gap21_hist"),
    ("Emp: B (4 gap SoP + 21 gap pairs) vs D", "balibase_d_hist", "balibase_b_hist"),
    ("Emp: E-LearnedSoP vs D", "balibase_d_hist", "balibase_e_learned_hist"),
    ("Emp: D+consistency vs D", "balibase_d_hist", "balibase_d_cons_hist"),
]


def load(tag):
    """{seed: per-family results of one model} (same files as family_bootstrap.py)"""
    out = {}
    for f in glob.glob(str(P / f"per_batch_{tag}_seed*.csv")) + glob.glob(str(P / f"per_batch_{tag}_seeds5-9_seed*.csv")):
        out[re.search(r"_seed(\d+)\.csv$", f).group(1)] = pd.read_csv(f, dtype={"code1": str})
    return out


rows, lines = [], []
for lab, base, new in PAIRS:
    a, b = load(base), load(new)
    seeds = sorted(set(a) & set(b))
    if not seeds:
        lines.append(f"{lab}: no common seeds ({base}, {new})")
        continue
    d = pd.concat([a[s].merge(b[s], on="code1", suffixes=("_b", "_n")).assign(seed=s) for s in seeds])
    d["closer_b"] = (d.pick_dseq_b < d.sop_pick_dseq_b).astype(float)
    d["closer_n"] = (d.pick_dseq_n < d.sop_pick_dseq_n).astype(float)
    fam = d.groupby("code1")[["pick_dseq_b", "pick_dseq_n", "closer_b", "closer_n"]].mean()

    rng = np.random.default_rng(0)
    idx = np.arange(len(fam))
    bd, bc = [], []   # bootstrap differences: chosen d_seq, success rate
    for _ in range(B):
        f = fam.iloc[rng.choice(idx, len(idx))]
        bd.append((f.pick_dseq_n - f.pick_dseq_b).mean())
        bc.append(100 * (f.closer_n - f.closer_b).mean())

    md = 0.03 * fam.pick_dseq_b.mean()   # margin for d_seq
    mc = 5.0                             # margin for the success rate (points)
    for name, v, est, m in (("d_seq", np.array(bd), (fam.pick_dseq_n - fam.pick_dseq_b).mean(), md),
                            ("success", np.array(bc), 100 * (fam.closer_n - fam.closer_b).mean(), mc)):
        lo, hi = np.percentile(v, [5, 95])
        bound = max(abs(lo), abs(hi))
        rows.append(dict(test=lab, measure=name, seeds=len(seeds), families=len(fam), estimate=est, ci90_lo=lo, ci90_hi=hi,
                         margin=m, equivalent=bool(lo > -m and hi < m), bound=bound))
        lines.append(f"{lab:42s} {name:8s} est {est:+.4f}  90% CI [{lo:+.4f}, {hi:+.4f}]  margin ±{m:.4f}  "
                     f"{'EQUIVALENT' if lo > -m and hi < m else 'not shown'}  (bound {bound:.4f}; {len(seeds)} seeds, {len(fam)} families)")

out = Path("results/equivalence")
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "equivalence_tests.csv", index=False)
(out / "equivalence_tests.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
