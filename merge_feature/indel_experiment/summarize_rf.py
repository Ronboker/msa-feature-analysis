"""Table of the random forest runs of run_rf.py (results/*_rf.json): train / validation / test per-batch Pearson,
the train - validation gap, and top50. Writes results/rf_summary.csv
"""
import json
from pathlib import Path
import pandas as pd
SETS = {"baseline_only": "OrthoMaM", "merged_features": "Merged", "model_a": "Model A", "model_b": "Model B",
        "model_c": "Model C", "model_d": "Model D", "model_e": "Model E", "model_e_learned": "E-LearnedSoP"}
rows = []
for key, label in SETS.items():
    f = Path(f"results/{key}_rf.json")
    if not f.exists():
        continue
    for seed, r in json.loads(f.read_text())["runs"].items():
        rows.append({"set": label, "seed": seed, "train": r["train"]["avg_per_msa_corr"], "validation": r["validation"]["avg_per_msa_corr"],
                     "test": r["test"]["avg_per_msa_corr"], "top50 test": r["test"]["top50_percentage"], "pearson test": r["test"]["pearson_r"]})
df = pd.DataFrame(rows)
t = df.groupby("set", sort=False).mean(numeric_only=True)
t.insert(3, "gap train-val", t["train"] - t["validation"])
t.insert(0, "seeds", df.groupby("set", sort=False).size())
print("Random Forest (Model 2 setup) - per-batch Pearson, mean over seeds")
print(t.round(4).to_string())
t.to_csv("results/rf_summary.csv")
