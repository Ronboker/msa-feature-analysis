"""
Overfitting summary (report 4.3.3): reads the run_history.py results (results/*_hist.json).

For every model (mean over its seeds): clean scores on train / validation / test families,
the train-minus-validation and train-minus-test gaps (bigger gap = more overfitting),
epochs trained (EarlyStopping) and the best epoch. Also draws the training curves.
Writes results/overfitting_summary.csv, results/overfitting_per_run.csv, results/overfitting_curves.png
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = {"baseline_only": "OrthoMaM", "merged_features": "Merged", "model_a": "Model A", "model_b": "Model B",
        "model_c": "Model C", "model_d": "Model D", "model_d_subst2pairs": "Model D-12+pairs",
        "model_d_unw2pairs": "Model D-16+pairs", "model_a_dayhoff": "Model A+Dayhoff", "model_d_nosubst": "Model D-12"}
ORDER = [k for k in BASE] + [f"{k}_model1" for k in BASE]
LABEL = {**{k: f"{v} | Model 2" for k, v in BASE.items()}, **{f"{k}_model1": f"{v} | Model 1" for k, v in BASE.items()},
         **{f"{k}_tuned": f"{v} (Optuna) | Model 2" for k, v in BASE.items()}}
ORDER += [f"{k}_tuned" for k in BASE]
METRICS = ["avg_per_msa_corr", "pearson_r", "top50_percentage", "mse"]

files = {Path(f).name[:-len("_hist.json")]: json.loads(Path(f).read_text()) for f in glob.glob("results/*_hist.json")}
if not files:
    raise SystemExit("no results/*_hist.json yet - run run_history.py first")
names = [n for n in ORDER if n in files] + sorted(n for n in files if n not in ORDER)

rows = []
for n in names:
    for seed, r in files[n]["runs"].items():
        row = {"model": LABEL.get(n, n), "seed": int(seed), "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
               "final_train_loss_keras": r["history"]["loss"][-1], "final_val_loss_keras": r["history"]["val_loss"][-1]}
        for part in ("train", "validation", "test"):
            for k in METRICS:
                row[f"{part}_{k}"] = r[part][k]
        for k in METRICS:
            row[f"gap_train_val_{k}"] = r["train"][k] - r["validation"][k]
            row[f"gap_train_test_{k}"] = r["train"][k] - r["test"][k]
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv("results/overfitting_per_run.csv", index=False)

summary = df.groupby("model", sort=False).mean(numeric_only=True).drop(columns="seed")
summary.insert(0, "n_seeds", df.groupby("model", sort=False).size())
summary.to_csv("results/overfitting_summary.csv")

pd.set_option("display.width", 220, "display.max_columns", 30)
show = pd.DataFrame({
    "seeds": summary["n_seeds"],
    "r_batch train": summary["train_avg_per_msa_corr"], "r_batch val": summary["validation_avg_per_msa_corr"],
    "r_batch test": summary["test_avg_per_msa_corr"], "gap tr-val": summary["gap_train_val_avg_per_msa_corr"],
    "top50 train": summary["train_top50_percentage"], "top50 val": summary["validation_top50_percentage"],
    "top50 test": summary["test_top50_percentage"],
    "mse train": summary["train_mse"], "mse val": summary["validation_mse"],
    "epochs": summary["epochs_run"], "best ep": summary["best_epoch"],
})
print(show.round(4).to_string())
print("\ngap tr-val = train score minus validation score of the same network (bigger = more overfitting).")

# training curves, one panel per model
ncol = min(5, len(names))
nrow = int(np.ceil(len(names) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), squeeze=False)
for ax in axes.flat[len(names):]:
    ax.axis("off")
axes = axes.flat
for ax, n in zip(axes, names):
    for seed, r in files[n]["runs"].items():
        h = r["history"]
        ep = np.arange(1, len(h["loss"]) + 1)
        ax.plot(ep, h["loss"], color="#4C72B0", alpha=.7, label="train loss" if seed == list(files[n]["runs"])[0] else None)
        ax.plot(ep, h["val_loss"], color="#DD8452", alpha=.7, label="validation loss" if seed == list(files[n]["runs"])[0] else None)
    ax.set_title(LABEL.get(n, n))
    ax.set_xlabel("epoch")
    ax.grid(alpha=.3)
axes[0].set_ylabel("Keras loss")
axes[0].legend(fontsize=8)
fig.suptitle("Training curves (train loss includes dropout; one line per seed)")
fig.tight_layout()
fig.savefig("results/overfitting_curves.png", dpi=130)
print("written: results/overfitting_summary.csv, results/overfitting_per_run.csv, results/overfitting_curves.png")
