"""
Learning curve (Model 2): Model A and Model D trained on 25 / 50 / 75 / 100% of the training families
(run_history.py --frac; 100% = the normal run). Validation and test families are always the same.
Question: does more data close the gap between Model A and Model D, and how many families would be needed?
Fits score(n) = a - b / n (n = number of training families) per model and extrapolates to 1.5x / 2x / 3x the
current number of families. The extrapolation is a rough guide only (4 points, 3 seeds each).
Writes only new files: results/learning_curve.csv, results/learning_curve.png
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = {"model_d": "Model D", "model_a": "Model A"}
FRACS = {25: "_frac25", 50: "_frac50", 75: "_frac75", 100: ""}
rows = []
for key, label in MODELS.items():
    for pct, suf in FRACS.items():
        f = Path(f"results/{key}{suf}_hist.json")
        if not f.exists():
            continue
        for seed, r in json.loads(f.read_text())["runs"].items():
            n = r.get("n_train_families")
            rows.append({"model": label, "pct": pct, "seed": seed, "n_families": n,
                         "train": r["train"]["avg_per_msa_corr"], "validation": r["validation"]["avg_per_msa_corr"],
                         "test": r["test"]["avg_per_msa_corr"], "top50_test": r["test"]["top50_percentage"]})
df = pd.DataFrame(rows)
full_n = df[(df.pct == 75) & df.n_families.notna()].n_families.mean() / 0.75 if (df.pct == 75).any() else 218
df["n_families"] = df["n_families"].fillna(round(full_n))     # older 100% runs did not store it
df["gap"] = df["train"] - df["validation"]
t = df.groupby(["model", "pct"]).agg(n_families=("n_families", "mean"), train=("train", "mean"), validation=("validation", "mean"),
                                     test=("test", "mean"), test_sd=("test", "std"), gap=("gap", "mean"),
                                     top50_test=("top50_test", "mean"), seeds=("seed", "count")).reset_index()
pd.set_option("display.width", 200)
print("Learning curve - per-batch Pearson (Model 2), mean over seeds")
print(t.round(4).to_string(index=False))
t.to_csv("results/learning_curve.csv", index=False)

print("\nFit  score(n) = a - b/n  and extrapolation (rough):")
pred = {}
for label in MODELS.values():
    s = t[t.model == label]
    if len(s) < 3:
        continue
    x = 1.0 / s.n_families.to_numpy()
    for what in ("test", "gap"):
        b, a = np.polyfit(x, s[what].to_numpy(), 1)
        n0 = s.n_families.max()
        pred[(label, what)] = (a, b)
        ex = ", ".join(f"{m}x ({int(m * n0)} fam): {a + b / (m * n0):.4f}" for m in (1, 1.5, 2, 3))
        print(f"  {label:8s} {what:5s}: limit (infinite data) {a:.4f} | {ex}")
if ("Model A", "test") in pred and ("Model D", "test") in pred:
    aA, bA = pred[("Model A", "test")]; aD, bD = pred[("Model D", "test")]
    n0 = t.n_families.max()
    print(f"\n  gap Model D - Model A on test: now {(aD + bD / n0) - (aA + bA / n0):.4f}, "
          f"at 2x {(aD + bD / (2 * n0)) - (aA + bA / (2 * n0)):.4f}, infinite data {aD - aA:.4f}")
    if aA >= aD:
        print("  -> with enough data Model A would reach Model D")
    else:
        print("  -> even with unlimited data the fit keeps Model A below Model D (missing information, not data)")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for label, c in (("Model D", "#4C72B0"), ("Model A", "#DD8452")):
    s = t[t.model == label]
    ax[0].errorbar(s.n_families, s.test, yerr=s.test_sd, marker="o", color=c, label=label, capsize=3)
    ax[1].plot(s.n_families, s.gap, marker="o", color=c, label=label)
ax[0].set_title("Test score vs number of training families"); ax[0].set_xlabel("training families"); ax[0].set_ylabel("per-batch Pearson (test)")
ax[1].set_title("Overfitting gap (train - validation)"); ax[1].set_xlabel("training families"); ax[1].set_ylabel("gap")
for a_ in ax:
    a_.grid(alpha=.3); a_.legend()
fig.tight_layout(); fig.savefig("results/learning_curve.png", dpi=130)
print("written: results/learning_curve.csv, results/learning_curve.png")
