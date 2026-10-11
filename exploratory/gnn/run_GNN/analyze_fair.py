"""
Collects every run of run_fair.py (5 datasets x 2 configs x 5 seeds), checks
the comparison is fair, and summarizes it as a table + one chart.

Per run it computes, from the saved predictions + true scores:
  pearson_r            - overall Pearson (from the run's own metrics)
  avg_per_msa_corr     - Pearson inside each test family, averaged (run metrics)
  per_family_spearman  - Spearman inside each test family, averaged (the ranking goal)

No overall Spearman: Model 2 rank-scales labels within each family, so its
predictions are not comparable across families - only within-family
correlations are meaningful for both configs.
  top50_percentage     - % families where the chosen MSA is among the 50 truly best (run metrics)
  win_vs_sop_pct       - % families where the model's pick beats the max-SoP pick
  mean_regret_model    - true score of the pick minus the family's best (lower = better)

Outputs:
  results/fair_summary.csv  - mean and std over seeds for every config x dataset x metric
  results/fair_runs.csv     - every single run
  results/fair_comparison.png      - both configs together (dots, mean ± std)
  results/fair_bars_model1.png     - Model 1 only (bars, mean ± std)
  results/fair_bars_model2.png     - Model 2 only (bars, mean ± std)

Usage:
    python analyze_fair.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pick_best_vs_sop import FEATURES_CANDIDATES, TRUE_SCORE, SOP_SCORE, PRED_SCORE, evaluate

DATASETS = ["baseline_only", "merged_features", "model_a", "model_b", "model_c", "model_d", "merged_gnn"]
LABELS = {
    "baseline_only": "OrthoMaM",
    "merged_features": "Merged",
    "model_a": "Model A",
    "model_b": "Model B",
    "model_c": "Model C",
    "model_d": "Model D",
    "merged_gnn": "Merged + GNN",
}
CONFIGS = {"model1": "Model 1 (regression)", "model2": "Model 2 (ranking)"}
SEEDS = [12345, 1, 2, 3, 4]

# (metric, panel title, higher is better)
PANELS = [
    ("pearson_r", "Pearson r (all test MSAs)", True),
    ("avg_per_msa_corr", "Pearson r inside a family (mean)", True),
    ("per_family_spearman", "Spearman r inside a family (mean)", True),
    ("top50_percentage", "Pick is in the true top 50 (% families)", True),
    ("win_vs_sop_pct", "Pick beats the max-SoP pick (% families)", True),
    ("mean_regret_model", "Regret of the pick vs best MSA (lower = better)", False),
]

# reference palette, light mode: categorical slots 1-2 + text/surface tokens
SERIES_COLOR = {"model1": "#2a78d6", "model2": "#eb6834"}
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"


def tag(name: str, config: str) -> str:
    return name if config == "model2" else f"{name}_{config}"


def prediction_file(name: str, config: str, seed: int) -> Path:
    t = f"{tag(name, config)}_seed{seed}"
    return Path(f"models/{t}/prediction_DL_{t}_mode1_dseq_from_true.csv")


def load_features() -> pd.DataFrame:
    features_file = next((p for p in FEATURES_CANDIDATES if Path(p).is_file()), None)
    if features_file is None:
        sys.exit(f"merged_features.csv not found in any of {FEATURES_CANDIDATES}")
    df = pd.read_csv(features_file, usecols=["code", "code1", TRUE_SCORE, SOP_SCORE],
                     dtype={"code": str, "code1": str})
    df = df[df[TRUE_SCORE] != "ERROR"]
    df[TRUE_SCORE] = df[TRUE_SCORE].astype(float)
    return df


def run_metrics(name: str, config: str) -> dict[int, dict]:
    path = Path(f"results/{tag(name, config)}_fair.json")
    if not path.is_file():
        return {}
    with open(path) as f:
        return {int(r["random_state"]): r for r in json.load(f)["runs"]}


def collect(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for config in CONFIGS:
        for name in DATASETS:
            metrics = run_metrics(name, config)
            if not metrics:
                continue
            for seed in SEEDS:
                pred_path = prediction_file(name, config, seed)
                if not pred_path.is_file() or seed not in metrics:
                    continue
                preds = pd.read_csv(pred_path, dtype={"code": str, "code1": str})
                df = features.merge(preds, on=["code", "code1"], how="inner")
                fam_rho = [spearmanr(g[TRUE_SCORE], g[PRED_SCORE])[0] for _, g in df.groupby("code1")]
                pick, fam_df = evaluate(features, str(pred_path))
                rows.append({
                    "config": config, "dataset": name, "seed": seed,
                    "test_families": frozenset(fam_df["code1"]),
                    "pearson_r": metrics[seed]["pearson_r"],
                    "avg_per_msa_corr": metrics[seed]["avg_per_msa_corr"],
                    "per_family_spearman": float(np.nanmean(fam_rho)),
                    "top50_percentage": metrics[seed]["top50_percentage"],
                    "win_vs_sop_pct": pick["win_vs_sop_pct"],
                    "mean_regret_model": pick["mean_regret_model"],
                })
    return pd.DataFrame(rows)


def check_fair(runs: pd.DataFrame):
    for seed, g in runs.groupby("seed"):
        if g["test_families"].nunique() > 1:
            sys.exit(f"UNFAIR: seed {seed} has different test families across runs")
    print(f"fairness check passed: {len(runs)} runs, same test families per seed")


def plot(summary: pd.DataFrame, n_seeds: pd.DataFrame, out_path: str):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), facecolor=SURFACE)
    x = np.arange(len(DATASETS))
    offset = {"model1": -0.12, "model2": 0.12}

    for ax, (metric, title, higher_better) in zip(axes.flat, PANELS):
        ax.set_facecolor(SURFACE)
        for config, label in CONFIGS.items():
            s = summary[(summary["config"] == config)].set_index("dataset").reindex(DATASETS)
            if s[f"{metric}_mean"].isna().all():
                continue
            ax.errorbar(x + offset[config], s[f"{metric}_mean"], yerr=s[f"{metric}_std"],
                        fmt="o", ms=8, color=SERIES_COLOR[config], ecolor=SERIES_COLOR[config],
                        elinewidth=2, capsize=4, capthick=2, label=label,
                        markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
        ax.set_xticks(x, [LABELS[d] for d in DATASETS])
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, labelcolor=TEXT_PRIMARY)
    seeds_note = ", ".join(f"{CONFIGS[c].split(' (')[0]}: {int(n)}" for c, n in n_seeds.items())
    fig.suptitle("Fair comparison on the same test families - mean ± std over seeds",
                 x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=13)
    fig.text(0.01, 0.935, f"Seeds per point (min) - {seeds_note}. Error bars = std over seeds.",
             color=TEXT_SECONDARY, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    print(f"Saved {out_path}")


def plot_config_bars(summary: pd.DataFrame, config: str, out_path: str):
    s = summary[summary["config"] == config].set_index("dataset").reindex(DATASETS)
    if s["n_seeds"].isna().all():
        return
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), facecolor=SURFACE)
    x = np.arange(len(DATASETS))

    for ax, (metric, title, higher_better) in zip(axes.flat, PANELS):
        ax.set_facecolor(SURFACE)
        mean, std = s[f"{metric}_mean"], s[f"{metric}_std"]
        ax.bar(x, mean, width=0.6, color=SERIES_COLOR[config], edgecolor=SURFACE, linewidth=2, zorder=2)
        ax.errorbar(x, mean, yerr=std, fmt="none", ecolor=TEXT_PRIMARY, elinewidth=1.5,
                    capsize=5, capthick=1.5, zorder=3)
        top = (mean + std).max()
        for xi, m, sd in zip(x, mean, std):
            if not np.isnan(m):
                ax.text(xi, m + sd + top * 0.015, f"{m:.4f}" if top < 0.1 else (f"{m:.3f}" if top < 5 else f"{m:.1f}"),
                        ha="center", va="bottom", color=TEXT_PRIMARY, fontsize=9)
        ax.set_ylim(0, top * 1.12)
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
        ax.set_xticks(x, [LABELS[d] for d in DATASETS])
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    n = int(s["n_seeds"].min())
    fig.suptitle(f"{CONFIGS[config]} - mean ± std over {n} seeds, same test families for every dataset",
                 x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    features = load_features()
    runs = collect(features)
    if runs.empty:
        sys.exit("no finished runs found - run run_fair.py first")
    check_fair(runs)
    # only chart the datasets that were actually run in this folder
    DATASETS[:] = [d for d in DATASETS if d in set(runs["dataset"])]

    metric_cols = [m for m, _, _ in PANELS]
    Path("results").mkdir(exist_ok=True)
    runs.drop(columns="test_families").to_csv("results/fair_runs.csv", index=False)

    grouped = runs.groupby(["config", "dataset"])[metric_cols]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=0).add_suffix("_std"))
    summary["n_seeds"] = grouped.size()
    summary = summary.reset_index()
    summary.to_csv("results/fair_summary.csv", index=False)

    for config, label in CONFIGS.items():
        s = summary[summary["config"] == config].set_index("dataset").reindex(DATASETS).dropna(how="all")
        if s.empty:
            continue
        print(f"\n=== {label} - mean ± std over seeds ===")
        table = pd.DataFrame({
            m: s[f"{m}_mean"].map("{:.4f}".format) + " ± " + s[f"{m}_std"].map("{:.4f}".format)
            for m in metric_cols
        })
        table["n_seeds"] = s["n_seeds"].astype(int)
        print(table.rename(index=LABELS).to_string())

    n_seeds = summary.groupby("config")["n_seeds"].min()
    plot(summary, n_seeds, "results/fair_comparison.png")
    for config in CONFIGS:
        plot_config_bars(summary, config, f"results/fair_bars_{config}.png")
    print("Saved results/fair_summary.csv and results/fair_runs.csv")


if __name__ == "__main__":
    main()
