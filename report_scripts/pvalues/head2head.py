"""Table 3 head-to-head (Tal): for 'X vs Y', % of test MSA-batches where X's chosen MSA has a lower d_seq than Y's,
% where Y's is lower, and % ties. Per seed, then mean over the paired seeds. Source: results/paper_metrics/per_batch_<tag>_seed<s>.csv
X - Y: difference of the two percentages per seed, mean and 95% t-interval over seeds; P: paired t over seeds;
q: Benjamini-Hochberg over these 24 comparisons (not part of the 286-test FDR set of combine_fdr.py).
Writes head2head_table3.csv next to this file. Usage: python head2head.py"""
import glob, re
import pandas as pd
from scipy import stats
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
PM = str(HERE.parents[1] / "merge_feature" / "indel_experiment" / "results" / "paper_metrics") + "/"
C = [("Sim: D-NoSubSoP vs D", "model_d", "model_d_nosubst"),
     ("Sim: E vs D", "model_d", "model_d_subst2pairs"),
     ("Sim: E-NoGapSoP vs E", "model_d_subst2pairs", "model_d_unw2pairs"),
     ("Sim: A vs D", "model_d", "model_a"),
     ("Sim: E-LearnedSoP vs D", "model_d_hist", "model_e_learned_hist"),
     ("Sim: Model 1 E raw vs D", "model_d_model1_hist", "model_d_subst2pairs_model1_hist"),
     ("Sim: Model 1 E norm. vs D", "model_d_model1_hist", "model_e_pairnorm_model1_hist"),
     ("Sim: D + cons. vs D", "model_d_hist", "model_d_cons_hist"),
     ("Sim: E + cons. vs D + cons.", "model_d_cons_hist", "model_e_cons_hist"),
     ("Emp: D-NoSubSoP vs D", "balibase_d_hist", "balibase_d_m12_hist"),
     ("Emp: E vs D", "balibase_d_hist", "balibase_e_hist"),
     ("Emp: A vs D", "balibase_d_hist", "balibase_a_hist"),
     ("Emp: B vs A", "balibase_a_hist", "balibase_b_hist"),
     ("Emp: B vs D", "balibase_d_hist", "balibase_b_hist"),
     ("Emp: E_gap21 vs D", "balibase_d_hist", "balibase_e_gap21_hist"),
     ("Emp: C_gap21 vs D", "balibase_d_hist", "balibase_c_gap21_hist"),
     ("Emp: C_gap21 vs B", "balibase_b_hist", "balibase_c_gap21_hist"),
     ("Emp: No struct. B vs D", "balibase_d_noguid_hist", "balibase_b_noguid_hist"),
     ("Emp: No struct. C_gap21 vs D", "balibase_d_noguid_hist", "balibase_c_gap21_noguid_hist"),
     ("Emp: D vs D_nostruct", "balibase_d_noguid_hist", "balibase_d_hist"),
     ("Emp: D + cons. vs D", "balibase_d_hist", "balibase_d_cons_hist"),
     ("Emp: D_nostruct + cons. vs D_nostruct", "balibase_d_noguid_hist", "balibase_d_cons_nostruct_hist"),
     ("Emp: D_nostruct + cons. vs D", "balibase_d_hist", "balibase_d_cons_nostruct_hist"),
     ("Emp: D_nostruct + cons. vs D + cons.", "balibase_d_cons_hist", "balibase_d_cons_nostruct_hist")]
def seeds(tag):
    return {re.search(r"_seed(\d+)\.csv$", f).group(1): f for f in glob.glob(f"{PM}per_batch_{tag}_seed*.csv")}
rows = []
for label, base, new in C:
    sb, sn = seeds(base), seeds(new)
    common = sorted(set(sb) & set(sn), key=int)
    xw, yw, ti, diffs = [], [], [], []
    for s in common:
        a = pd.read_csv(sb[s])[["code1", "pick_dseq"]]
        b = pd.read_csv(sn[s])[["code1", "pick_dseq"]]
        m = a.merge(b, on="code1", suffixes=("_y", "_x"))
        x = (m.pick_dseq_x < m.pick_dseq_y).sum(); y = (m.pick_dseq_x > m.pick_dseq_y).sum(); n = len(m)
        xw.append(100 * x / n); yw.append(100 * y / n); ti.append(100 * (n - x - y) / n); diffs.append(100 * (x - y) / n)
    d = np.array(diffs)
    half = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    rows.append(dict(comparison=label, base=base, new=new, seeds=len(common),
                     X_closer_pct=round(np.mean(xw), 1), Y_closer_pct=round(np.mean(yw), 1), tie_pct=round(np.mean(ti), 1),
                     diff_XminusY=round(d.mean(), 1), ci_lo=round(d.mean() - half, 1), ci_hi=round(d.mean() + half, 1),
                     paired_t_P_over_seeds=stats.ttest_1samp(d, 0).pvalue))
out = pd.DataFrame(rows)
out["q_BH_24"] = stats.false_discovery_control(out.paired_t_P_over_seeds)
out.to_csv(HERE / "head2head_table3.csv", index=False)
pd.set_option("display.width", 250)
print(out.drop(columns=["base", "new"]).to_string(index=False))
