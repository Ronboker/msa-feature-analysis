"""
Visual comparison of up to 3 training results (whichever files exist):
    baseline_only        - baseline (SoP incl.) only, no pair-count feature
    merged_features       - baseline (SoP incl.) + pair-count feature together
    no_sop_plus_ron        - SoP removed, pair-count feature kept (+ rest of baseline)

For each, prefers the 5-seed stability result (<name>_stability.json, from
run_stability.py) over the single-run result (<name>_metrics.json) when both
exist - the stability file gives a mean + error bar (std across 5 different
random_state splits) instead of one single-seed number.

All runs use the SAME 340 families / SAME MODEL2 training config - the only
thing that differs between the three is which columns are in the input CSV.

Writes:
    comparison_chart.png   - a 3-panel bar chart (correlation metrics /
                              top-50% ranking metric / loss metrics), with
                              error bars wherever stability data is available

Usage:
    python compare_results.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT_PNG = HERE / "comparison_chart.png"

# (name, metrics.json path, stability.json path, display label, categorical color slot)
CANDIDATES = [
    ("baseline_only", HERE / "baseline_only_metrics.json", HERE / "baseline_only_stability.json",
     "baseline only", "#2a78d6"),                                                                  # slot 1 blue
    ("merged_features", HERE / "merged_features_metrics.json", HERE / "merged_features_stability.json",
     "baseline + pair-count", "#eb6834"),                                                           # slot 2 orange
    ("no_sop_plus_ron", HERE / "no_sop_experiment" / "no_sop_plus_ron_metrics.json", HERE / "no_sop_plus_ron_stability.json",
     "no SoP + pair-count", "#1baf7a"),                                                             # slot 3 aqua
]

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
SURFACE = "#fcfcfb"


def as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_run(metrics_path, stability_path):
    """Returns (metrics_dict, errors_dict_or_None, is_stability_bool)."""
    if stability_path.exists():
        with open(stability_path) as f:
            data = json.load(f)
        summary = data["summary"]
        metrics = {k: v["mean"] for k, v in summary.items()}
        errors = {k: v["std"] for k, v in summary.items()}
        return metrics, errors, True
    if metrics_path.exists():
        with open(metrics_path) as f:
            return json.load(f), None, False
    return None, None, False


def bar_panel(ax, labels, series, title, ylim=None, pct=False):
    """series: list of (values, errors_or_None, color, name) - one per run present."""
    n = len(series)
    width = 0.8 / max(n, 1)
    x = range(len(labels))
    for i, (vals, errs, color, name) in enumerate(series):
        offset = (i - (n - 1) / 2) * width
        yerr = errs if errs is not None else None
        bars = ax.bar([xi + offset for xi in x], vals, width, color=color, label=name, zorder=3,
                       yerr=yerr, capsize=3,
                       error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1, "zorder": 4})
        for j, bar in enumerate(bars):
            h = bar.get_height()
            e = errs[j] if errs is not None else 0
            label = f"{h:.1f}%" if pct else f"{h:.3f}"
            if errs is not None:
                label += f"\n±{e:.1f}" if pct else f"\n±{e:.3f}"
            ax.annotate(label, (bar.get_x() + bar.get_width() / 2, h + e),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color=INK_SECONDARY, linespacing=1.3)

    ax.set_title(title, fontsize=11, color=INK_PRIMARY, loc="left", fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9, color=INK_SECONDARY)
    ax.tick_params(axis="y", labelsize=8, colors=INK_MUTED)
    ax.grid(axis="y", color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(INK_MUTED)
    if ylim:
        ax.set_ylim(*ylim)


def main():
    runs = []  # list of (label, color, metrics_dict, errors_dict_or_None, is_stability)
    for name, mpath, spath, label, color in CANDIDATES:
        metrics, errors, is_stab = load_run(mpath, spath)
        if metrics is not None:
            runs.append((label, color, metrics, errors, is_stab))

    if len(runs) < 2:
        sys.exit(
            "Need at least 2 runs to compare. Found: "
            + (", ".join(l for l, _, _, _, _ in runs) if runs else "none")
            + ". Run the matching training/stability script(s) first."
        )

    for label, _, _, _, is_stab in runs:
        print(f"{label}: {'5-seed stability (mean +/- std)' if is_stab else 'single run (no error bars)'}")

    corr_keys = [
        ("pearson_r", "pearson_r"),
        ("avg_per_msa_corr", "avg per-MSA corr"),
        ("median_per_msa_corr", "median per-MSA corr"),
        ("avg_per_msa_topk_corr", "avg per-MSA top-k corr"),
    ]
    loss_keys = [
        ("mse", "mse"),
        ("test_loss", "test_loss"),
        ("val_loss", "val_loss"),
    ]

    def build_panel_data(keys):
        labels = []
        series = [([], [] if errs is not None else None, color, label) for label, color, _, errs, _ in runs]
        for key, disp in keys:
            vals = [as_float(m.get(key)) for _, _, m, _, _ in runs]
            if all(v is not None for v in vals):
                labels.append(disp)
                for (vlist, elist, _, _), v, (_, _, _, errs, _) in zip(series, vals, runs):
                    vlist.append(v)
                    if elist is not None:
                        elist.append(errs.get(key, 0) if errs else 0)
        return labels, series

    corr_labels, corr_series = build_panel_data(corr_keys)
    loss_labels, loss_series = build_panel_data(loss_keys)

    top50_vals = [as_float(m.get("top50_percentage")) for _, _, m, _, _ in runs]
    top50_ok = all(v is not None for v in top50_vals)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), facecolor=SURFACE,
                              gridspec_kw={"width_ratios": [2.2, 0.8, 1.4]})
    for ax in axes:
        ax.set_facecolor(SURFACE)

    bar_panel(axes[0], corr_labels, corr_series, "Correlation metrics (higher = better)", ylim=(0, 1.05))

    if top50_ok:
        series = [([v], [errs.get("top50_percentage", 0)] if errs else None, color, label)
                  for (label, color, _, errs, _), v in zip(runs, top50_vals)]
        bar_panel(axes[1], ["top50%"], series, "Top-50% ranking (higher = better)", ylim=(0, 100), pct=True)
    else:
        axes[1].axis("off")

    bar_panel(axes[2], loss_labels, loss_series, "Loss metrics (lower = better)")

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=len(runs), frameon=False,
               bbox_to_anchor=(0.5, 1.1), fontsize=10, labelcolor=INK_PRIMARY)
    any_stability = any(is_stab for _, _, _, _, is_stab in runs)
    subtitle = "mean +/- std over 5 seeds where available" if any_stability else "single run each"
    fig.suptitle(f"Feature-set comparison (MODEL2, same 340 families - {subtitle})",
                 fontsize=12, color=INK_PRIMARY, y=1.18, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    print(f"\nSaved comparison chart to {OUT_PNG}")

    print("\n=== summary ===")
    header = f"{'metric':<26}" + "".join(f"{label:>24}" for label, _, _, _, _ in runs)
    print(header)
    all_keys = corr_keys + [("top50_percentage", "top50_percentage")] + loss_keys
    for key, disp in all_keys:
        vals = [as_float(m.get(key)) for _, _, m, _, _ in runs]
        if any(v is None for v in vals):
            continue
        cells = []
        for v, (_, _, _, errs, _) in zip(vals, runs):
            if errs is not None:
                cells.append(f"{v:.4f}+/-{errs.get(key, 0):.4f}")
            else:
                cells.append(f"{v:.4f}")
        row = f"{disp:<26}" + "".join(f"{c:>24}" for c in cells)
        print(row)


if __name__ == "__main__":
    main()
