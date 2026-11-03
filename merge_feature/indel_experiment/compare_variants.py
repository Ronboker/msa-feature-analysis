"""
Model E variants: which way reduces Model E's overfitting without losing performance?
Reads results/<tag>_hist.json (run_history.py) for Model D, Model E and every variant; uses the seeds all of
them share; prints mean train / validation / test per-batch Pearson, the overfitting gap, top50, #features,
and paired t-tests (vs Model D and vs Model E) on the test score and on the gap.
Writes only new files: results/model_e_variants_summary.csv
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

RUNS = {"model_d_hist": "Model D", "model_d_subst2pairs_hist": "Model E",
        "model_e_dayhoff_hist": "E-Dayhoff (28 group pairs)", "model_e_210_hist": "E-210 (no gap pairs)",
        "model_e_learned_hist": "E-LearnedSoP (1 feature)",
        "model_e_learned231_hist": "E-LearnedSoP231 (1 feature, incl. gap pairs)", "model_e_lasso_hist": "E-Lasso (selected pairs)",
        "model_e_l1input_hist": "E-L1input (Lasso in net)", "model_d_subst2pairs_tunedcv_hist": "E-Optuna3 (3-split tuning)"}
import sys
# --config model1: the same comparison for the Model 1 runs (<name>_model1_hist.json)
if "--config" in sys.argv and sys.argv[sys.argv.index("--config") + 1] == "model1":
    RUNS = {k.replace("_hist", "_model1_hist"): v for k, v in RUNS.items()}
data = {}
for tag, label in RUNS.items():
    f = Path(f"results/{tag}.json")
    if f.exists():
        data[label] = json.loads(f.read_text())["runs"]
# each model is compared on the seeds it shares with Model D and Model E (so 10-seed runs use all 10)
refs = [r for r in ("Model D", "Model E") if r in data]


def col(label, part, key="avg_per_msa_corr"):
    return np.array([data[label][s][part][key] for s in seeds])


rows = []
for label, runs in data.items():
    seeds = sorted(set(runs).intersection(*[set(data[r]) for r in refs]), key=int)
    tr, va, te = col(label, "train"), col(label, "validation"), col(label, "test")
    gap = tr - va
    r = {"model": label, "seeds": len(seeds), "n_features": runs[seeds[0]].get("n_features"), "pairs_kept": runs[seeds[0]].get("n_pairs_kept"),
         "train": tr.mean(), "validation": va.mean(), "test": te.mean(), "gap": gap.mean(),
         "top50_test": col(label, "test", "top50_percentage").mean()}
    for ref in ("Model D", "Model E"):
        if ref in data and label != ref:
            dt = te - col(ref, "test"); dg = gap - (col(ref, "train") - col(ref, "validation"))
            r[f"test vs {ref[-1]}"] = dt.mean(); r[f"t test vs {ref[-1]}"] = stats.ttest_rel(te, col(ref, "test"))[0]
            r[f"gap vs {ref[-1]}"] = dg.mean()
    rows.append(r)
df = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(df.round(4).to_string(index=False))
df.to_csv("results/model_e_variants_summary.csv", index=False)
print("\nGoal: gap close to Model D's AND test not below Model E/D (t vs D not significantly negative; |t|>2.78 with 5 seeds, 2.26 with 10).")
