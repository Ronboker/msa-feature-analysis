"""
Feature Correlation Heatmap — Top-K Most Inter-Correlated Features
===================================================================
Usage:
  python feature_correlation_top20.py --dataset balibase
  python feature_correlation_top20.py --dataset orthomam
  python feature_correlation_top20.py --dataset both
"""
from __future__ import annotations

import argparse
import sys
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

TOP_K = 20


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if c not in DROP_COLS and pd.api.types.is_numeric_dtype(df[c])]


def plot_top_k(name: str, path: Path, k: int = TOP_K) -> None:
    print(f"Processing {name} ...")
    df = pd.read_csv(path)
    feats = feature_cols(df)
    corr  = df[feats].fillna(0).corr()

    mask     = ~np.eye(len(feats), dtype=bool)
    mean_abs = corr.abs().where(mask).mean(axis=1)
    top_feats = mean_abs.nlargest(k).index.tolist()
    sub = corr.loc[top_feats, top_feats]

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(sub.values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="equal")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.03, label="Pearson r")

    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(top_feats, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(top_feats, fontsize=9)

    for i in range(k):
        for j in range(k):
            val   = sub.values[i, j]
            color = "white" if abs(val) > 0.65 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7.5, color=color, fontweight="bold")

    ax.set_title(f"{name} — Top {k} Most Inter-Correlated Features",
                 fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    out = OUT_DIR / f"{name.lower()}_top{k}_correlation.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["balibase", "orthomam", "both"],
                        default="both")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    datasets = (
        list(DATA_FILES.items())
        if args.dataset == "both"
        else [(args.dataset, DATA_FILES[args.dataset])]
    )
    for name, path in datasets:
        plot_top_k(name.upper(), path, k=args.top_k)


if __name__ == "__main__":
    main()
