"""
Summarizes the GNN proof of concept (Model 1, poc_base vs poc_gnn, 5 seeds):
per seed the test family, within-family Spearman, regret, rank of the picked
MSA and whether it beats the max-SoP pick - same metrics as analyze_fair.py.

Usage:
    python poc_summary.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "indel_experiment"))
from pick_best_vs_sop import PRED_SCORE, SOP_SCORE, TRUE_SCORE, evaluate  # noqa: E402

DATASETS = {"poc_base": "without GNN", "poc_gnn": "with GNN"}
SEEDS = [12345, 1, 2, 3, 4]


def main():
    features = pd.read_csv("poc_base.csv", usecols=["code", "code1", TRUE_SCORE, SOP_SCORE],
                           dtype={"code": str, "code1": str})
    rows = []
    for name, label in DATASETS.items():
        with open(f"results/{name}_model1_fair.json") as f:
            metrics = {r["random_state"]: r for r in json.load(f)["runs"]}
        for seed in SEEDS:
            tag = f"{name}_model1_seed{seed}"
            path = f"models/{tag}/prediction_DL_{tag}_mode1_dseq_from_true.csv"
            pick, fam = evaluate(features, path)
            preds = features.merge(pd.read_csv(path, dtype={"code": str, "code1": str}), on=["code", "code1"])
            rows.append({
                "features": label, "seed": seed, "test_family": fam["code1"].iloc[0],
                "pearson_r": metrics[seed]["pearson_r"],
                "spearman_in_family": spearmanr(preds[TRUE_SCORE], preds[PRED_SCORE])[0],
                "picked_rank": int(fam["model_rank"].iloc[0]),
                "sop_rank": int(fam["sop_rank"].iloc[0]),
                "regret": pick["mean_regret_model"],
                "beats_sop": fam["vs_sop"].iloc[0],
            })
    out = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    out.to_csv("results/poc_summary.csv", index=False)
    print(out.round(4).to_string(index=False))
    print("\nmean over seeds:")
    print(out.groupby("features")[["pearson_r", "spearman_in_family", "picked_rank", "regret"]]
          .agg(["mean", "std"]).round(4).to_string())
    print("\nSaved results/poc_summary.csv")


if __name__ == "__main__":
    main()
