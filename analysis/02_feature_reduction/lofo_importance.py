"""
Leave-One-Feature-Out (LOFO) Feature Importance
================================================
Trains a RandomForestRegressor with 5-fold GroupKFold CV (groups = gene family
"code1"), drops each feature one at a time, and measures how much the Pearson r
on held-out folds drops.

Usage
-----
python lofo_importance.py [balibase | orthomam | combined]

  balibase  — run on BAliBASE only   (code1 = string IDs, e.g. "BBS20008")
  orthomam  — run on OrthoMaM only   (code1 = integer IDs, e.g. 1264)
  combined  — concatenate both CSVs  (code1 normalised to str)

Default: both models run sequentially (balibase then orthomam).

Target  : dseq_from_true  (continuous regression)
Metric  : mean Pearson r across 5-fold GroupKFold (groups = code1)

Runtime note
------------
Each CSV is ~500K rows.  Full-dataset LOFO with RF would take many hours.
N_SAMPLE below caps each dataset at a stratified subsample.  None = full data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from tqdm import tqdm

# ── CONFIG ────────────────────────────────────────────────────────────────────
LAB_ROOT = Path(__file__).resolve().parents[2]   # …/lab/

DATASET_FILES = {
    "balibase": LAB_ROOT / "balibase_features_w_aligner_090426.csv",
    "orthomam": LAB_ROOT / "orthomam_features_w_aligner_090426.csv",
}

TARGET_COL  = "dseq_from_true"
GROUP_COL   = "code1"          # gene family — used for GroupKFold

# Columns to drop before modelling (IDs and leakage targets)
DROP_COLS = {
    "code",           # MSA filename — not a feature
    "aligner",        # single value in these files — uninformative
    "ssp_from_true",  # another quality score → leakage
    "dpos_from_true", # another quality score → leakage
}

N_FOLDS   = 5
N_SAMPLE  = 50_000   # None → use all rows (slow); int → stratified subsample per dataset
SEED      = 42

# RF hyperparams
RF_PARAMS = dict(n_estimators=150, max_features=0.5, random_state=SEED, n_jobs=-1)

OUT_DIR = Path(__file__).parent / "ablation_output" / "lofo"
OUT_DIR.mkdir(parents=True, exist_ok=True)
# ─────────────────────────────────────────────────────────────────────────────


# ── I/O ───────────────────────────────────────────────────────────────────────

def load_single(dataset_name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Load one dataset (balibase or orthomam), subsample, and return (X, y, groups).

    Parameters
    ----------
    dataset_name : "balibase" or "orthomam"

    Returns
    -------
    X      : feature matrix (DataFrame, numeric only, NaN-imputed)
    y      : target array (float32)
    groups : code1 labels as strings (used by GroupKFold)
    """
    path = DATASET_FILES[dataset_name]
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    raw = pd.read_csv(path, low_memory=False)
    print(f"  Loaded {path.name}: {len(raw):,} rows × {len(raw.columns)} cols")

    # Normalise GROUP_COL to str (orthomam uses int IDs)
    raw[GROUP_COL] = raw[GROUP_COL].astype(str)

    if N_SAMPLE and N_SAMPLE < len(raw):
        frac = N_SAMPLE / len(raw)
        raw = (raw.groupby(GROUP_COL, group_keys=False)
                  .apply(lambda g: g.sample(frac=frac, random_state=SEED)
                                    if len(g) > 1 else g,
                         include_groups=True)
                  .reset_index(drop=True))
        print(f"  Subsampled to {len(raw):,} rows  (stratified by {GROUP_COL})")

    drop = DROP_COLS | {TARGET_COL, GROUP_COL}
    feature_cols = [c for c in raw.columns if c not in drop]
    X = raw[feature_cols].select_dtypes(include=[np.number])
    X = X.fillna(X.mean())

    y      = raw[TARGET_COL].values.astype(np.float32)
    groups = raw[GROUP_COL].values

    print(f"  Feature matrix : {X.shape[0]:,} rows × {X.shape[1]} features")
    print(f"  Target         : mean={y.mean():.4f}  std={y.std():.4f}")
    print(f"  Groups (code1) : {len(np.unique(groups))} unique families")
    return X, y, groups


def load_combined() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Load and concatenate both datasets (code1 normalised to str).
    Each dataset is subsampled independently before concatenation so both
    contribute equally regardless of their original size difference.
    """
    X_parts, y_parts, g_parts = [], [], []
    for name in ("balibase", "orthomam"):
        X_i, y_i, g_i = load_single(name)
        # prefix code1 to avoid collisions between datasets
        g_i = np.array([f"{name}_{g}" for g in g_i])
        X_parts.append(X_i)
        y_parts.append(y_i)
        g_parts.append(g_i)

    # Align columns — use intersection (handles balibase-only cols like MEAN_COL_SCORE)
    cols = sorted(set(X_parts[0].columns) & set(X_parts[1].columns))
    X = pd.concat([X_parts[0][cols], X_parts[1][cols]], ignore_index=True)
    y = np.concatenate(y_parts)
    groups = np.concatenate(g_parts)
    print(f"\n  Combined: {len(y):,} rows × {len(cols)} shared features")
    return X, y, groups


# ── CV helper ─────────────────────────────────────────────────────────────────

def cv_pearson_r(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    **rf_kwargs,
) -> float:
    """
    Run GroupKFold CV and return the mean Pearson r across folds.
    """
    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_rs = []
    for tr_idx, te_idx in gkf.split(X, y, groups):
        rf = RandomForestRegressor(**{**RF_PARAMS, **rf_kwargs})
        rf.fit(X[tr_idx], y[tr_idx])
        y_hat = rf.predict(X[te_idx])
        r, _ = pearsonr(y[te_idx], y_hat)
        fold_rs.append(r)
    return float(np.mean(fold_rs))


# ── LOFO ──────────────────────────────────────────────────────────────────────

def run_lofo(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
) -> pd.DataFrame:
    """
    Leave-One-Feature-Out importance.

    Returns a DataFrame sorted by Performance_Drop (most important first).
    """
    feat_names = list(X.columns)
    X_arr = X.values.astype(np.float32)

    print(f"\n[1/2] Baseline CV ({N_FOLDS} folds) …")
    baseline_r = cv_pearson_r(X_arr, y, groups)
    print(f"      Baseline Pearson r = {baseline_r:.4f}")

    print(f"\n[2/2] LOFO loop over {len(feat_names)} features …")
    records = []
    for i, feat in enumerate(tqdm(feat_names, desc="LOFO", unit="feat")):
        # drop column i
        mask = np.ones(len(feat_names), dtype=bool)
        mask[i] = False
        X_reduced = X_arr[:, mask]

        lofo_r = cv_pearson_r(X_reduced, y, groups)
        records.append({
            "Feature":          feat,
            "Baseline_Score":   round(baseline_r, 6),
            "LOFO_Score":       round(lofo_r, 6),
            "Performance_Drop": round(baseline_r - lofo_r, 6),
        })

    results = (pd.DataFrame(records)
                 .sort_values("Performance_Drop", ascending=False)
                 .reset_index(drop=True))
    return results


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_lofo(
    results: pd.DataFrame,
    top_n: int = 40,
    label: str = "dataset",
    tag: str = "dataset",
) -> Path:
    """
    Horizontal bar chart of LOFO importance, top_n features.
    Green = removal hurts (important); red = removal helps (noisy).
    """
    top = results.head(top_n).iloc[::-1]   # reverse so best is at top
    colors = ["#2ecc71" if d > 0 else "#e74c3c" for d in top["Performance_Drop"]]

    fig, ax = plt.subplots(figsize=(14, max(8, top_n * 0.28)))
    bars = ax.barh(top["Feature"], top["Performance_Drop"],
                   color=colors, alpha=0.85, height=0.7)

    ax.axvline(0, color="black", linewidth=1)

    for bar, val in zip(bars, top["Performance_Drop"]):
        x = bar.get_width()
        ax.text(x + (0.0003 if x >= 0 else -0.0003),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.4f}", va="center",
                ha="left" if x >= 0 else "right",
                fontsize=7.5, color="#222")

    baseline = results["Baseline_Score"].iloc[0]
    sample_str = f"{N_SAMPLE:,}" if N_SAMPLE else "full"
    ax.set_xlabel(
        f"Performance Drop  (Baseline Pearson r − LOFO r)\n"
        f"Baseline = {baseline:.4f}  |  Positive = feature is useful",
        fontsize=11,
    )
    ax.set_title(
        f"LOFO Feature Importance  [{label.upper()}]  —  Top {top_n} of {len(results)} features\n"
        f"{N_FOLDS}-fold GroupKFold CV  |  RF n_estimators={RF_PARAMS['n_estimators']}"
        f"  |  N={sample_str} rows",
        fontsize=13, fontweight="bold",
    )
    legend_h = [
        mpatches.Patch(color="#2ecc71", label="Removal hurts → feature is important"),
        mpatches.Patch(color="#e74c3c", label="Removal helps → feature is noisy / redundant"),
    ]
    ax.legend(handles=legend_h, fontsize=10, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    out = OUT_DIR / f"lofo_{tag}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return out


def plot_lofo_full(
    results: pd.DataFrame,
    label: str = "dataset",
    tag: str = "dataset",
) -> Path:
    """
    Full-feature scatter: rank vs Performance_Drop, coloured by sign.
    """
    n = len(results)
    ranks = np.arange(1, n + 1)
    drops = results["Performance_Drop"].values
    colors = ["#2ecc71" if d > 0 else "#e74c3c" for d in drops]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.scatter(ranks, drops, c=colors, alpha=0.7, s=40,
               edgecolors="white", linewidth=0.4)
    ax.axhline(0, color="black", linewidth=1)

    for idx in list(range(10)) + list(range(n - 5, n)):
        ax.annotate(results["Feature"].iloc[idx],
                    (ranks[idx], drops[idx]),
                    fontsize=6, xytext=(0, 6), textcoords="offset points",
                    ha="center", rotation=45,
                    color="#155724" if drops[idx] > 0 else "#721c24")

    ax.set_xlabel("Feature rank  (1 = most important)", fontsize=11)
    ax.set_ylabel("Performance Drop  (Pearson r)", fontsize=11)
    ax.set_title(f"LOFO — all {n} features ranked  [{label.upper()}]",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.2)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    out = OUT_DIR / f"lofo_{tag}_scatter.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return out


# ── MAIN ──────────────────────────────────────────────────────────────────────

def run_dataset(label: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> None:
    """Run the full LOFO pipeline for one dataset and save outputs."""
    tag = label.lower().replace(" ", "_")

    results = run_lofo(X, y, groups)

    csv_path = OUT_DIR / f"lofo_{tag}.csv"
    results.to_csv(csv_path, index=False)
    print(f"\nResults saved: {csv_path}")

    print(f"\nTop-15 most important features  [{label}]:")
    print(results.head(15).to_string(index=False))
    print(f"\nTop-10 most noisy / redundant   [{label}]:")
    print(results.tail(10).iloc[::-1].to_string(index=False))

    print("\nPlotting …")
    plot_lofo(results, top_n=min(40, len(results)), label=label, tag=tag)
    plot_lofo_full(results, label=label, tag=tag)
    print()


def main() -> None:
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "both"
    valid = {"balibase", "orthomam", "combined", "both"}
    if mode not in valid:
        print(f"Usage: python lofo_importance.py [{' | '.join(sorted(valid))}]")
        sys.exit(1)

    sample_str = f"{N_SAMPLE:,}" if N_SAMPLE else "full dataset"
    print("=" * 62)
    print("LOFO Feature Importance")
    print(f"  Mode    : {mode}")
    print(f"  Target  : {TARGET_COL}")
    print(f"  CV      : {N_FOLDS}-fold GroupKFold  (groups = {GROUP_COL})")
    print(f"  Sample  : {sample_str} per dataset")
    print(f"  RF      : {RF_PARAMS}")
    print("=" * 62)

    if mode == "both":
        for ds in ("balibase", "orthomam"):
            print(f"\n{'─'*62}")
            print(f"Dataset: {ds.upper()}")
            print("─" * 62)
            X, y, g = load_single(ds)
            run_dataset(ds, X, y, g)
    elif mode == "combined":
        print("\nLoading combined data …")
        X, y, g = load_combined()
        run_dataset("combined", X, y, g)
    else:
        print(f"\nLoading {mode} …")
        X, y, g = load_single(mode)
        run_dataset(mode, X, y, g)

    print("Done.")


if __name__ == "__main__":
    main()
