"""
Feature Correlation Heatmap — Full Matrix (all features)
=========================================================
Generates a full N×N Pearson correlation heatmap with feature names
and numeric values in each cell.

Usage:
  python feature_correlation_full.py --dataset balibase
  python feature_correlation_full.py --dataset orthomam
  python feature_correlation_full.py --dataset both
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR  = Path(__file__).resolve().parent

DATA_FILES = {
    "balibase": LAB_ROOT / "balibase_features_w_aligner_090426.csv",
    "orthomam": LAB_ROOT / "orthomam_features_w_aligner_090426.csv",
}

DROP_COLS = {"dseq_from_true", "ssp_from_true", "dpos_from_true",
             "code1", "code", "aligner"}


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c not in DROP_COLS and pd.api.types.is_numeric_dtype(df[c])]


def plot_full(name: str, path: Path) -> None:
    print(f"Processing {name} ...")
    df    = pd.read_csv(path)
    feats = feature_cols(df)
    corr  = df[feats].fillna(0).corr()
    n     = len(feats)

    cell_size = 0.55
    fig, ax = plt.subplots(figsize=(n * cell_size + 8, n * cell_size + 8))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="equal")
    plt.colorbar(im, ax=ax, fraction=0.015, pad=0.02, label="Pearson r")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(feats, rotation=90, fontsize=6.5, ha="center")
    ax.set_yticklabels(feats, fontsize=6.5)

    for i in range(n):
        for j in range(n):
            val   = corr.values[i, j]
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=3.5, color=color)

    ax.set_title(f"{name} — Feature Correlation Matrix ({n} features)",
                 fontsize=14, fontweight="bold", pad=14)
    plt.tight_layout()
    out = OUT_DIR / f"{name.lower()}_feature_correlation.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}  ({n}x{n})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["balibase", "orthomam", "both"],
                        default="both")
    args = parser.parse_args()

    datasets = (
        list(DATA_FILES.items())
        if args.dataset == "both"
        else [(args.dataset, DATA_FILES[args.dataset])]
    )
    for name, path in datasets:
        plot_full(name.upper(), path)


if __name__ == "__main__":
    main()
