"""Report Table 7 (each model's own values).

Result: Mean of 10 seeds of success rate, chosen d_seq and within-family Pearson for every model.

Reads: results/paper_metrics/paper_metrics_per_run.csv
Writes: report_scripts/results/table7_model_values.csv

Note: Most of these models are trained by the r4_*.py scripts; --retrain here only trains the five empirical
      models that appear in this table alone, then scores every run again with paper_metrics.py.
Run: python table7_model_values.py            (analysis only, uses the saved runs)
     python table7_model_values.py --retrain  (also repeats the trainings; hours)
"""
from _run import *

import pandas as pd

SEEDS = '12345,1,2,3,4,5,6,7,8,9'
train(
    ['run_history.py', 'balibase_c', '--seeds', SEEDS],
    ['run_history.py', 'balibase_merged', '--seeds', SEEDS],
    ['run_history.py', 'balibase_e_learned', '--seeds', SEEDS],
    ['run_history.py', 'balibase_e_cons', '--seeds', SEEDS],
    ['run_history.py', 'balibase_e_noguid', '--seeds', SEEDS],
    ['paper_metrics.py'],
)

RUNS = [("Simulated, run set 1", t) for t in ["model_d", "model_d_nosubst", "model_d_subst2pairs", "model_d_unw2pairs", "model_a"]] + \
       [("Simulated, run set 2", t) for t in ["model_d_hist", "model_d_subst2pairs_hist", "model_e_learned_hist", "model_d_cons_hist", "model_e_cons_hist"]] + \
       [("Empirical", t) for t in ["balibase_d_hist", "balibase_d_m12_hist", "balibase_e_hist", "balibase_e_gap21_hist", "balibase_e_learned_hist",
        "balibase_a_hist", "balibase_b_hist", "balibase_c_hist", "balibase_c_gap21_hist", "balibase_merged_hist", "balibase_d_cons_hist",
        "balibase_e_cons_hist", "balibase_d_noguid_hist", "balibase_e_noguid_hist", "balibase_b_noguid_hist", "balibase_c_gap21_noguid_hist"]]
d = pd.read_csv(IE / "results" / "paper_metrics" / "paper_metrics_per_run.csv")
rows = []
for data, tag in RUNS:
    x = d[d.tag == tag]
    rows.append(dict(data=data, tag=tag, seeds=x.seed.nunique(), success_rate=round(x["closer_than_SoP_%"].mean(), 1),
                     chosen_dseq=round(x.mean_pick_dseq.mean(), 4), pearson=round(x.mean_batch_pearson_model.mean(), 4)))
t = pd.DataFrame(rows)
(HERE / "results").mkdir(exist_ok=True)
t.to_csv(HERE / "results" / "table7_model_values.csv", index=False)
print(t.to_string(index=False))
print("Names in the report: model_d_nosubst = D-NoSubSoP, model_d_subst2pairs = E, model_d_unw2pairs = E-NoGapSoP, *_noguid = *_nostruct.")
