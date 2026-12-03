"""TOST P values for the equivalence claims of the report.

Same data, pairs, bootstrap (2,000 resamples of the test MSA-batches, rng seed 0) and margins as
merge_feature/indel_experiment/equivalence_tests.py. For each pair the two one-sided P values are
P(diff <= -margin) and P(diff >= +margin) under the bootstrap distribution, (count + 1) / (B + 1);
P_TOST is the larger of the two. P_TOST < 0.05 <=> the 90% interval lies inside the margin.

Run from merge_feature/indel_experiment:  python ../../report_scripts/pvalues/tost_pvalues.py
Writes results/equivalence/tost_pvalues.csv
"""
import runpy, sys, numpy as np, pandas as pd
from pathlib import Path
src = runpy.run_path("equivalence_tests.py", run_name="not_main") if False else None
import glob, re
P = Path("results/paper_metrics"); B = 2000
PAIRS = [
    ("Sim: E vs D", "model_d_hist", "model_d_subst2pairs_hist"),
    ("Sim: E-LearnedSoP vs D", "model_d_hist", "model_e_learned_hist"),
    ("Sim: D-NoSubSoP vs D", "model_d", "model_d_nosubst"),
    ("Emp: D-NoSubSoP vs D", "balibase_d_hist", "balibase_d_m12_hist"),
    ("Emp: E vs D", "balibase_d_hist", "balibase_e_hist"),
    ("Emp: E_gap21 vs D", "balibase_d_hist", "balibase_e_gap21_hist"),
    ("Emp: B vs D", "balibase_d_hist", "balibase_b_hist"),
    ("Emp: E-LearnedSoP vs D", "balibase_d_hist", "balibase_e_learned_hist"),
    ("Emp: D+consistency vs D", "balibase_d_hist", "balibase_d_cons_hist"),
]
def load(tag):
    out = {}
    for f in glob.glob(str(P / f"per_batch_{tag}_seed*.csv")) + glob.glob(str(P / f"per_batch_{tag}_seeds5-9_seed*.csv")):
        out[re.search(r"_seed(\d+)\.csv$", f).group(1)] = pd.read_csv(f, dtype={"code1": str})
    return out
rows = []
for lab, base, new in PAIRS:
    a, b = load(base), load(new); seeds = sorted(set(a) & set(b))
    d = pd.concat([a[s].merge(b[s], on="code1", suffixes=("_b", "_n")).assign(seed=s) for s in seeds])
    d["closer_b"] = (d.pick_dseq_b < d.sop_pick_dseq_b).astype(float)
    d["closer_n"] = (d.pick_dseq_n < d.sop_pick_dseq_n).astype(float)
    fam = d.groupby("code1")[["pick_dseq_b", "pick_dseq_n", "closer_b", "closer_n"]].mean()
    rng = np.random.default_rng(0); idx = np.arange(len(fam)); bd, bc = [], []
    for _ in range(B):
        f = fam.iloc[rng.choice(idx, len(idx))]
        bd.append((f.pick_dseq_n - f.pick_dseq_b).mean()); bc.append(100 * (f.closer_n - f.closer_b).mean())
    for name, v, m in (("d_seq", np.array(bd), 0.03 * fam.pick_dseq_b.mean()), ("success", np.array(bc), 5.0)):
        pl = ((v <= -m).sum() + 1) / (B + 1); pu = ((v >= m).sum() + 1) / (B + 1)
        lo, hi = np.percentile(v, [5, 95])
        rows.append(dict(test=lab, measure=name, margin=m, ci90_lo=lo, ci90_hi=hi, p_lower=pl, p_upper=pu, p_tost=max(pl, pu)))
out = pd.DataFrame(rows); Path("results/equivalence").mkdir(parents=True, exist_ok=True)
out.to_csv("results/equivalence/tost_pvalues.csv", index=False)
pd.set_option("display.width", 200); print(out.to_string(index=False))
