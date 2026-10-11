"""
Paired significance tests between feature sets. Because every dataset was
tested on exactly the same families in each seed (split_by_family_id), two
datasets can be compared family by family instead of only by their means.

For each config (Model 1 / Model 2) and each comparison X vs Y:
  seed level   - mean of the per-seed difference (X - Y) and in how many of the
                 5 seeds X was better
  family level - per-family difference, averaged over the seeds in which the
                 family was in the test set (so each family counts once), then a
                 Wilcoxon signed-rank test; p-values are Holm-corrected over all
                 tests in the table

Metrics (all computed on true scores, so comparable between configs):
  per_family_spearman - Spearman(true, predicted) inside the family (higher = better)
  regret              - true score of the picked MSA minus the family's best (lower = better)
  top50_hit           - 1 if the picked MSA is among the 50 truly best (higher = better)

Training-noise floor: Model D and OrthoMaM are the same data (Model D vs OrthoMaM),
so their difference is pure training randomness (TF is not deterministic). For each
config x metric its |mean difference| is the noise floor; a comparison counts as a
real effect only if it is significant AND larger than that floor (beyond_noise).
Note the family-level Wilcoxon test alone cannot see this randomness - it can flag
the D vs OrthoMaM difference itself as "significant".

Output: results/paired_tests.csv, results/paired_tests.png (difference per family,
mean with 95% CI, signed so that right = X is better)

Usage:
    python paired_tests.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from analyze_fair import (CONFIGS, GRID, LABELS, SEEDS, SERIES_COLOR, SURFACE, TEXT_PRIMARY,
                          TEXT_SECONDARY, load_features, prediction_file)
from pick_best_vs_sop import PRED_SCORE, TRUE_SCORE, TOP_N

COMPARISONS = [
    ("merged_features", "baseline_only", "pairs on top of the full baseline"),
    ("model_a", "merged_features", "SoP match/mismatch replaced by the pairs"),
    ("model_c", "model_a", "dropping the indel part of SoP"),
    ("model_b", "model_a", "dropping the 210 amino-acid pairs"),
    ("model_c", "merged_features", "no SoP at all vs everything"),
    ("model_c", "baseline_only", "pairs without SoP vs SoP without pairs"),
    ("model_a", "baseline_only", "pairs + indel part vs SoP without pairs"),
    ("merged_features", "model_d", "pairs on top of SoP (Model D = merged minus pairs)"),
    ("model_c", "model_d", "pairs without SoP vs SoP without pairs (Model D)"),
    ("model_a", "model_d", "pairs + indel part vs SoP without pairs (Model D)"),
    ("model_d", "baseline_only", "sanity check: Model D and OrthoMaM are the same data"),
    ("merged_gnn", "merged_features", "GNN embeddings on top of all features"),
]
# (metric, higher is better, panel title)
METRICS = [
    ("per_family_spearman", True, "Spearman inside a family"),
    ("regret", False, "Regret of the picked MSA"),
    ("top50_hit", True, "Pick is in the true top 50 (% points)"),
]
MUTED = "#a8a7a1"
NOISE_BAND = "#ecebe7"
NOISE_REF = "Model D vs OrthoMaM"  # same data -> difference = training randomness only


def per_family(features: pd.DataFrame, path) -> pd.DataFrame:
    preds = pd.read_csv(path, dtype={"code": str, "code1": str})
    df = features.merge(preds, on=["code", "code1"], how="inner")
    rows = []
    for fam, g in df.groupby("code1"):
        true = g[TRUE_SCORE].to_numpy()
        picked = true[g[PRED_SCORE].to_numpy().argmin()]
        rows.append({
            "code1": fam,
            "per_family_spearman": spearmanr(true, g[PRED_SCORE])[0],
            "regret": picked - true.min(),
            "top50_hit": float((true < picked).sum() + 1 <= TOP_N),
        })
    return pd.DataFrame(rows)


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adjusted = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adjusted[i] = running
    return adjusted.tolist()


def main():
    features = load_features()
    # skip comparisons whose runs don't exist yet (e.g. merged_gnn before the full GNN run)
    have = lambda name: all(prediction_file(name, c, s).is_file() for c in CONFIGS for s in SEEDS)  # noqa: E731
    skipped = [f"{LABELS[x]} vs {LABELS[y]}" for x, y, _ in COMPARISONS if not (have(x) and have(y))]
    if skipped:
        print(f"skipping (runs missing): {skipped}")
    COMPARISONS[:] = [c for c in COMPARISONS if have(c[0]) and have(c[1])]
    if not COMPARISONS:
        raise SystemExit("no comparison has all its runs yet - run run_fair.py first")
    needed = {d for c in COMPARISONS for d in c[:2]}
    fam = {}
    for config in CONFIGS:
        for name in needed:
            for seed in SEEDS:
                fam[(config, name, seed)] = per_family(features, prediction_file(name, config, seed)).set_index("code1")

    rows = []
    for config, config_label in CONFIGS.items():
        for x, y, meaning in COMPARISONS:
            for metric, higher_better, _ in METRICS:
                seed_diffs, fam_diffs = [], []
                for seed in SEEDS:
                    a, b = fam[(config, x, seed)][metric], fam[(config, y, seed)][metric]
                    assert a.index.equals(b.index) or set(a.index) == set(b.index), "families differ"
                    d = (a - b.reindex(a.index)).rename("diff").to_frame().assign(seed=seed)
                    seed_diffs.append(d["diff"].mean())
                    fam_diffs.append(d)
                per_fam = pd.concat(fam_diffs).groupby(level=0)["diff"].mean()
                nonzero = per_fam[per_fam != 0]
                p = wilcoxon(nonzero).pvalue if len(nonzero) > 0 else 1.0
                sign = 1 if higher_better else -1
                better = sign * per_fam  # > 0 means X is better
                half_ci = 1.96 * better.std(ddof=1) / np.sqrt(len(better))
                rows.append({
                    "config": config_label,
                    "comparison": f"{LABELS[x]} vs {LABELS[y]}",
                    "meaning": meaning,
                    "metric": metric,
                    "mean_diff": float(np.mean(seed_diffs)),
                    "seeds_x_better": int(sum(sign * d > 0 for d in seed_diffs)),
                    "n_families": len(per_fam),
                    "families_x_better_pct": 100 * float((sign * per_fam > 0).mean()),
                    "p_wilcoxon": p,
                    "improvement": better.mean(),
                    "ci_low": better.mean() - half_ci,
                    "ci_high": better.mean() + half_ci,
                })

    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_wilcoxon"].tolist())
    out["significant"] = out["p_holm"] < 0.05
    noise = (out[out["comparison"] == NOISE_REF].set_index(["config", "metric"])["improvement"].abs()
             .rename("noise_floor"))
    out = out.join(noise, on=["config", "metric"])
    out["noise_floor"] = out["noise_floor"].fillna(0.0)  # no noise reference run here -> significance only
    out["beyond_noise"] = (out["significant"] & (out["improvement"].abs() > out["noise_floor"])
                           & (out["comparison"] != NOISE_REF))
    out.to_csv("results/paired_tests.csv", index=False)

    for config_label, g in out.groupby("config", sort=False):
        print(f"\n=== {config_label} ===  (X vs Y: diff = X - Y; seeds = in how many of 5 seeds X was better)")
        view = g.assign(
            mean_diff=g["mean_diff"].map("{:+.4f}".format),
            seeds=g["seeds_x_better"].astype(str) + "/5",
            fam_better=g["families_x_better_pct"].map("{:.0f}%".format),
            p=g["p_holm"].map("{:.1e}".format),
            sig=g["significant"].map({True: "YES", False: "no"}),
            noise=g["noise_floor"].map("{:.4f}".format),
            real=g["beyond_noise"].map({True: "YES", False: "no"}),
        )[["comparison", "metric", "mean_diff", "seeds", "fam_better", "p", "sig", "noise", "real"]]
        print(view.to_string(index=False))
    plot(out, "results/paired_tests.png")
    print("\nSaved results/paired_tests.csv and results/paired_tests.png")


def plot(out: pd.DataFrame, out_path: str):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    configs = list(CONFIGS.values())
    comparisons = [f"{LABELS[x]} vs {LABELS[y]}" for x, y, _ in COMPARISONS]
    fig, axes = plt.subplots(len(configs), len(METRICS), figsize=(16, 2 + 0.85 * len(comparisons)),
                             facecolor=SURFACE)
    y = np.arange(len(comparisons))[::-1]
    scale = {"top50_hit": 100}  # show top50 as percentage points

    for r, config in enumerate(configs):
        color = SERIES_COLOR[[k for k, v in CONFIGS.items() if v == config][0]]
        for c, (metric, _, title) in enumerate(METRICS):
            ax = axes[r, c]
            ax.set_facecolor(SURFACE)
            g = out[(out["config"] == config) & (out["metric"] == metric)].set_index("comparison").reindex(comparisons)
            k = scale.get(metric, 1)
            nf = g["noise_floor"].iloc[0] * k
            ax.axvspan(-nf, nf, color=NOISE_BAND, zorder=0)
            ax.axvline(0, color=TEXT_SECONDARY, linewidth=1, zorder=1)
            for yi, (_, row) in zip(y, g.iterrows()):
                sig = bool(row["beyond_noise"])
                col = color if sig else MUTED
                ax.plot([row["ci_low"] * k, row["ci_high"] * k], [yi, yi], color=col, linewidth=2, zorder=2)
                ax.plot(row["improvement"] * k, yi, "o", ms=9, zorder=3,
                        markerfacecolor=col if sig else SURFACE, markeredgecolor=col, markeredgewidth=2)
            ax.set_yticks(y)
            ax.set_yticklabels(comparisons if c == 0 else [], color=TEXT_PRIMARY)
            ax.grid(axis="x", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
            lim = max(abs(g["ci_low"]).max(), abs(g["ci_high"]).max()) * k * 1.15
            ax.set_xlim(-lim, lim)
            ax.set_title(f"{config}\n{title}", color=TEXT_PRIMARY, fontsize=10.5, loc="left")
            if r == len(configs) - 1:
                ax.set_xlabel("← X worse        X better →", color=TEXT_SECONDARY)

    handles = [
        plt.Line2D([], [], marker="o", ms=9, linewidth=2, color=SERIES_COLOR["model1"], label="real effect (Model 1)"),
        plt.Line2D([], [], marker="o", ms=9, linewidth=2, color=SERIES_COLOR["model2"], label="real effect (Model 2)"),
        plt.Line2D([], [], marker="o", ms=9, linewidth=2, color=MUTED, markerfacecolor=SURFACE,
                   label="not significant or within noise"),
        plt.Rectangle((0, 0), 1, 1, color=NOISE_BAND, label="training-noise band"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=4, frameon=False, labelcolor=TEXT_PRIMARY)
    fig.suptitle("Paired comparison, family by family (X vs Y) - mean difference with 95% CI",
                 x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=13)
    fig.text(0.01, 0.955, "Same test families in every seed. Filled = real effect: significant (Wilcoxon on "
             "per-family differences, Holm, p < 0.05) AND larger than the training-noise band. Band = "
             "|Model D vs OrthoMaM|, the same data trained twice.", color=TEXT_SECONDARY, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
