"""
BAliBASE Full Feature Importance Analysis
==========================================
Runs all 5 importance methods on balibase_features_w_aligner_090426.csv,
then clusters features, computes Z_mean5/Z_mean3/Z_mean2, selects
representatives, and compares RF performance.

Methods
-------
1. Zero ablation   — zero out feature on test fold (no retrain)
2. Mean imputation — replace with train-fold mean on test fold (no retrain)
3. Bootstrap       — RF built-in feature_importances_ (averaged across folds)
4. SHAP            — mean |SHAP| on test fold (TreeExplainer)
5. LOFO            — loaded from lofo/lofo_balibase.csv (already computed)

Output: results_analyzer/ablation_output/balibase_analysis/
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
import seaborn as sns
import shap
from scipy.stats import pearsonr
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from tqdm import tqdm

# ── CONFIG ────────────────────────────────────────────────────────────────────
LAB_ROOT    = Path(__file__).resolve().parents[2]
DATA_FILE   = LAB_ROOT / "balibase_features_w_aligner_090426.csv"
ABL_DIR     = Path(__file__).parent / "ablation_output"
LOFO_CSV    = ABL_DIR / "lofo" / "lofo_balibase.csv"
OUT_DIR     = ABL_DIR / "balibase_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL  = "dseq_from_true"
GROUP_COL   = "code1"
DROP_COLS   = {"code", "aligner", "ssp_from_true", "dpos_from_true"}

N_FOLDS     = 5
N_SAMPLE    = 50_000
SEED        = 42
RF_PARAMS   = dict(n_estimators=150, max_features=0.5, random_state=SEED, n_jobs=-1)
CLUSTER_THR = 0.20   # distance threshold = 1 - |r| → |r| > 0.80
# ─────────────────────────────────────────────────────────────────────────────


# ── Helpers ───────────────────────────────────────────────────────────────────

def zs(s: np.ndarray) -> np.ndarray:
    return (s - s.mean()) / (s.std() + 1e-9)


def load_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    raw = pd.read_csv(DATA_FILE, low_memory=False)
    print(f"  Loaded {DATA_FILE.name}: {len(raw):,} rows × {len(raw.columns)} cols")

    raw[GROUP_COL] = raw[GROUP_COL].astype(str)

    if N_SAMPLE and N_SAMPLE < len(raw):
        frac = N_SAMPLE / len(raw)
        raw = (raw.groupby(GROUP_COL, group_keys=False)
                  .apply(lambda g: g.sample(frac=frac, random_state=SEED)
                                    if len(g) > 1 else g,
                         include_groups=True)
                  .reset_index(drop=True))
        print(f"  Subsampled to {len(raw):,} rows")

    drop = DROP_COLS | {TARGET_COL, GROUP_COL}
    feat_cols = [c for c in raw.columns if c not in drop]
    X = raw[feat_cols].select_dtypes(include=[np.number]).fillna(
        raw[feat_cols].select_dtypes(include=[np.number]).mean()
    )
    y      = raw[TARGET_COL].values.astype(np.float32)
    groups = raw[GROUP_COL].values
    print(f"  Feature matrix : {X.shape[0]:,} × {X.shape[1]}")
    print(f"  Groups         : {len(np.unique(groups))} families")
    return X, y, groups


# ── Methods ───────────────────────────────────────────────────────────────────

def run_zero_and_mean(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray
) -> tuple[pd.Series, pd.Series, float]:
    """
    Zero ablation + Mean imputation in one pass.
    Train once per fold, then perturb each feature on the test fold.
    Returns (delta_zero, delta_mean, baseline_r).
    """
    feat_names = list(X.columns)
    n_feat = len(feat_names)
    X_arr  = X.values.astype(np.float32)
    gkf    = GroupKFold(n_splits=N_FOLDS)

    baseline_rs   = []
    delta_zero_   = np.zeros(n_feat)
    delta_mean_   = np.zeros(n_feat)

    for tr_idx, te_idx in tqdm(gkf.split(X_arr, y, groups),
                                total=N_FOLDS, desc="Zero/Mean folds", leave=False):
        X_tr, X_te = X_arr[tr_idx], X_arr[te_idx].copy()
        y_tr, y_te = y[tr_idx], y[te_idx]
        col_means  = X_tr.mean(axis=0)

        rf = RandomForestRegressor(**RF_PARAMS)
        rf.fit(X_tr, y_tr)
        base_r, _ = pearsonr(y_te, rf.predict(X_te))
        baseline_rs.append(base_r)

        for i in range(n_feat):
            orig = X_te[:, i].copy()

            X_te[:, i] = 0.0
            r_zero, _ = pearsonr(y_te, rf.predict(X_te))
            delta_zero_[i] += (base_r - r_zero)

            X_te[:, i] = col_means[i]
            r_mean, _ = pearsonr(y_te, rf.predict(X_te))
            delta_mean_[i] += (base_r - r_mean)

            X_te[:, i] = orig

    baseline_r = float(np.mean(baseline_rs))
    delta_zero = pd.Series(delta_zero_ / N_FOLDS, index=feat_names, name="delta_zero")
    delta_mean = pd.Series(delta_mean_ / N_FOLDS, index=feat_names, name="delta_mean")
    print(f"  Baseline Pearson r = {baseline_r:.4f}")
    return delta_zero, delta_mean, baseline_r


def run_bootstrap(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray
) -> pd.Series:
    """RF built-in feature_importances_ averaged across CV folds."""
    feat_names = list(X.columns)
    X_arr = X.values.astype(np.float32)
    gkf   = GroupKFold(n_splits=N_FOLDS)
    imps  = np.zeros(len(feat_names))

    for tr_idx, _ in tqdm(gkf.split(X_arr, y, groups),
                           total=N_FOLDS, desc="Bootstrap folds", leave=False):
        rf = RandomForestRegressor(**RF_PARAMS)
        rf.fit(X_arr[tr_idx], y[tr_idx])
        imps += rf.feature_importances_

    boot = pd.Series(imps / N_FOLDS, index=feat_names, name="boot_importance")
    return boot


def run_shap(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray
) -> pd.Series:
    """Mean |SHAP| on test folds."""
    feat_names = list(X.columns)
    X_arr = X.values.astype(np.float32)
    gkf   = GroupKFold(n_splits=N_FOLDS)
    shap_sum = np.zeros(len(feat_names))

    for tr_idx, te_idx in tqdm(gkf.split(X_arr, y, groups),
                                total=N_FOLDS, desc="SHAP folds    ", leave=False):
        rf = RandomForestRegressor(**RF_PARAMS)
        rf.fit(X_arr[tr_idx], y[tr_idx])
        explainer  = shap.TreeExplainer(rf)
        shap_vals  = explainer.shap_values(X_arr[te_idx], check_additivity=False)
        shap_sum  += np.abs(shap_vals).mean(axis=0)

    shap_mean = pd.Series(shap_sum / N_FOLDS, index=feat_names, name="mean_shap")
    return shap_mean


# ── Combine scores ────────────────────────────────────────────────────────────

def combine_scores(
    feat_names: list[str],
    delta_zero: pd.Series,
    delta_mean: pd.Series,
    boot: pd.Series,
    shap_vals: pd.Series,
    lofo_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all 5 methods and compute Z_mean5, Z_mean3, Z_mean2."""
    lofo = lofo_df.set_index("Feature")["Performance_Drop"]
    # align to common features
    common = [f for f in feat_names if f in lofo.index]
    sc = pd.DataFrame({"feature": common})
    sc = sc.set_index("feature")
    sc["delta_zero"] = delta_zero.loc[common].values
    sc["delta_mean"] = delta_mean.loc[common].values
    sc["boot"]       = boot.loc[common].values
    sc["shap"]       = shap_vals.loc[common].values
    sc["lofo"]       = lofo.loc[common].values

    # Z-scores (positive = important)
    sc["z_zero"] = zs(-sc["delta_zero"])   # more negative delta = more important
    sc["z_mean"] = zs(-sc["delta_mean"])
    sc["z_boot"] = zs( sc["boot"])
    sc["z_shap"] = zs( sc["shap"])
    sc["z_lofo"] = zs( sc["lofo"])

    sc["Z_mean5"] = (sc["z_zero"] + sc["z_mean"] + sc["z_boot"] + sc["z_shap"] + sc["z_lofo"]) / 5
    sc["Z_mean3"] = (sc["z_boot"] + sc["z_shap"] + sc["z_lofo"]) / 3
    sc["Z_mean2"] = (sc["z_shap"] + sc["z_lofo"]) / 2

    return sc.reset_index()


# ── Clustering ────────────────────────────────────────────────────────────────

def cluster_features(
    X: pd.DataFrame,
    scores: pd.DataFrame,
    score_col: str,
    label: str,
) -> pd.DataFrame:
    """
    Hierarchical clustering (|r| > 0.80).
    Representative = feature with highest score_col in each cluster.
    Returns DataFrame with cluster_id, representative, is_rep, score.
    """
    feat_names = list(X.columns)
    # keep only features that have scores
    scored = scores.set_index("feature")
    common = [f for f in feat_names if f in scored.index]
    X_sub  = X[common]

    corr = X_sub.corr()
    dist = np.clip(np.nan_to_num(1 - corr.abs().values, nan=1.0), 0, None)
    np.fill_diagonal(dist, 0)
    Z_link = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z_link, t=CLUSTER_THR, criterion="distance")

    cl = pd.DataFrame({"feature": common, "cluster_id": labels})
    cl["score"] = scored.loc[common, score_col].values

    # pick representative with highest score per cluster
    rep_idx = cl.groupby("cluster_id")["score"].idxmax()
    cl["representative"] = cl.groupby("cluster_id")["feature"].transform(
        lambda g: g.loc[rep_idx[g.name]]
    )
    cl["is_rep"] = cl["feature"] == cl["representative"]
    print(f"  [{label}] {labels.max()} clusters from {len(common)} features")
    return cl


# ── RF comparison ─────────────────────────────────────────────────────────────

def rf_cv_r(
    X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, feat_list: list[str]
) -> float:
    X_arr = X[feat_list].values.astype(np.float32)
    gkf   = GroupKFold(n_splits=N_FOLDS)
    rs    = []
    for tr, te in gkf.split(X_arr, y, groups):
        rf = RandomForestRegressor(**RF_PARAMS)
        rf.fit(X_arr[tr], y[tr])
        r, _ = pearsonr(y[te], rf.predict(X_arr[te]))
        rs.append(r)
    return float(np.mean(rs))


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_method_comparison(scores: pd.DataFrame, baseline_r: float) -> None:
    """Bar charts of Z_mean5, Z_mean3, Z_mean2 side by side — top 30 each."""
    fig, axes = plt.subplots(1, 3, figsize=(28, 14))
    combos = [
        ("Z_mean5", "#2c3e50", "Z_mean5  (all 5 methods)"),
        ("Z_mean3", "#1a7a4a", "Z_mean3  (Boot + SHAP + LOFO)"),
        ("Z_mean2", "#2980b9", "Z_mean2  (SHAP + LOFO)"),
    ]
    for ax, (col, color, title) in zip(axes, combos):
        top = scores.nlargest(30, col).iloc[::-1]
        clrs = ["#2ecc71" if v > 0 else "#e74c3c" for v in top[col]]
        ax.barh(top["feature"], top[col], color=clrs, alpha=0.85, height=0.7)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_title(title, fontsize=12, fontweight="bold", color=color)
        ax.set_xlabel("Z-score (positive = important)", fontsize=10)
        ax.grid(axis="x", alpha=0.2)
        for sp in ["top", "right"]: ax.spines[sp].set_visible(False)

    plt.suptitle(
        f"BAliBASE — Feature importance comparison\n"
        f"Baseline r={baseline_r:.4f}  |  RF n_est={RF_PARAMS['n_estimators']}  "
        f"|  N={N_SAMPLE:,}  |  {N_FOLDS}-fold GroupKFold",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    out = OUT_DIR / "method_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def plot_rf_comparison(comparison: dict[str, float], baseline_r: float) -> None:
    """Bar chart comparing RF r across different feature sets."""
    labels = list(comparison.keys())
    vals   = list(comparison.values())
    colors = ["#7f8c8d", "#2c3e50", "#1a7a4a", "#2980b9"][:len(labels)]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(labels, vals, color=colors, alpha=0.85, width=0.5)
    ax.set_ylim(max(0, min(vals) - 0.05), 1.0)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.003,
                f"r={val:.4f}", ha="center", fontsize=11, fontweight="bold")
    ax.axhline(baseline_r, color="gray", linewidth=1, linestyle=":", alpha=0.6,
               label=f"Baseline (all features) r={baseline_r:.4f}")
    ax.set_ylabel("Pearson r  (5-fold GroupKFold CV)", fontsize=11)
    ax.set_title(
        "BAliBASE — RF performance: all features vs top-40 representatives\n"
        "Representatives selected by Z_mean5 / Z_mean3 / Z_mean2",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.2)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    plt.tight_layout()
    out = OUT_DIR / "rf_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def plot_pairwise_scatter(scores: pd.DataFrame) -> None:
    """Pairwise scatter matrix of the 5 Z-scores."""
    z_cols = ["z_zero", "z_mean", "z_boot", "z_shap", "z_lofo"]
    labels = ["Zero", "Mean", "Boot", "SHAP", "LOFO"]
    n = len(z_cols)
    fig, axes = plt.subplots(n, n, figsize=(16, 16))
    for i, (ci, li) in enumerate(zip(z_cols, labels)):
        for j, (cj, lj) in enumerate(zip(z_cols, labels)):
            ax = axes[i, j]
            if i == j:
                ax.hist(scores[ci], bins=20, color="#3498db", alpha=0.7)
                ax.set_title(li, fontsize=11, fontweight="bold")
            else:
                ax.scatter(scores[cj], scores[ci], alpha=0.5, s=20, color="#2c3e50")
                r, _ = pearsonr(scores[ci], scores[cj])
                ax.set_title(f"r={r:+.2f}", fontsize=9,
                             color="#1a7a4a" if abs(r) > 0.5 else "#e74c3c")
            if i == n-1: ax.set_xlabel(lj, fontsize=9)
            if j == 0:   ax.set_ylabel(li, fontsize=9)
            ax.tick_params(labelsize=7)
    plt.suptitle("Pairwise agreement between 5 importance methods  [BAliBASE]",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = OUT_DIR / "pairwise_scatter.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


def plot_cluster_heatmap(X: pd.DataFrame, cl: pd.DataFrame,
                         score_col: str, label: str) -> None:
    """Heatmap of representative × representative correlations."""
    reps = (cl[cl["is_rep"]]
              .sort_values("score", ascending=False)["feature"].tolist())
    rep_corr = X[reps].corr()
    short = [f[:25] + ".." if len(f) > 27 else f for f in reps]

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(rep_corr, annot=False, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                ax=ax, mask=np.eye(len(reps), dtype=bool),
                xticklabels=short, yticklabels=short,
                linewidths=0.3, linecolor="#eee",
                cbar_kws={"shrink": 0.6, "label": "Pearson r"})
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=7, rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=7)
    ax.set_title(
        f"Cluster representatives correlation matrix  [{label}]\n"
        f"{len(reps)} representatives  |  sorted by {score_col}  |  |r|<0.80 by construction",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    out = OUT_DIR / f"heatmap_{label.lower().replace(' ','_')}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out.name}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 62)
    print("BAliBASE Full Feature Importance Analysis")
    print(f"  N_SAMPLE={N_SAMPLE:,}  |  RF n_est={RF_PARAMS['n_estimators']}"
          f"  |  {N_FOLDS}-fold GroupKFold")
    print("=" * 62)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("\n[1/6] Loading data …")
    X, y, groups = load_data()
    feat_names = list(X.columns)

    # ── 2. Zero + Mean ablation ───────────────────────────────────────────────
    print("\n[2/6] Zero ablation + Mean imputation …")
    delta_zero, delta_mean, baseline_r = run_zero_and_mean(X, y, groups)
    pd.DataFrame({"feature": feat_names,
                  "delta_zero": delta_zero.values,
                  "delta_mean": delta_mean.values}
    ).to_csv(OUT_DIR / "zero_mean_ablation.csv", index=False)
    print("  Saved: zero_mean_ablation.csv")

    # ── 3. Bootstrap ──────────────────────────────────────────────────────────
    print("\n[3/6] Bootstrap importance …")
    boot = run_bootstrap(X, y, groups)
    pd.DataFrame({"feature": feat_names, "boot_importance": boot.values}
    ).to_csv(OUT_DIR / "bootstrap.csv", index=False)
    print("  Saved: bootstrap.csv")

    # ── 4. SHAP ───────────────────────────────────────────────────────────────
    print("\n[4/6] SHAP …")
    shap_vals = run_shap(X, y, groups)
    pd.DataFrame({"feature": feat_names, "mean_shap": shap_vals.values}
    ).to_csv(OUT_DIR / "shap.csv", index=False)
    print("  Saved: shap.csv")

    # ── 5. Combine with LOFO ──────────────────────────────────────────────────
    print("\n[5/6] Combining scores …")
    if not LOFO_CSV.exists():
        print(f"  WARNING: LOFO file not found at {LOFO_CSV}")
        print("  Run lofo_importance.py balibase first.")
        sys.exit(1)
    lofo_df = pd.read_csv(LOFO_CSV)
    scores  = combine_scores(feat_names, delta_zero, delta_mean,
                             boot, shap_vals, lofo_df)
    scores.to_csv(OUT_DIR / "all_scores.csv", index=False)
    print("  Saved: all_scores.csv")

    # Print top-10 per metric
    for col in ["Z_mean5", "Z_mean3", "Z_mean2"]:
        top10 = scores.nlargest(10, col)[["feature", col]].to_string(index=False)
        print(f"\n  Top-10 by {col}:\n{top10}")

    # ── 6. Clustering + RF comparison ─────────────────────────────────────────
    print("\n[6/6] Clustering + RF comparison …")
    comparison = {"All features\n(155)": baseline_r}
    cluster_dfs = {}

    for score_col, label in [("Z_mean5", "Z_mean5"), ("Z_mean3", "Z_mean3"), ("Z_mean2", "Z_mean2")]:
        cl = cluster_features(X, scores, score_col, label)
        cl.to_csv(OUT_DIR / f"clusters_{label}.csv", index=False)
        reps = cl[cl["is_rep"]]["feature"].tolist()
        r_val = rf_cv_r(X, y, groups, reps)
        comparison[f"{label}\n({len(reps)} reps)"] = r_val
        print(f"  RF with {len(reps)} reps ({label}): r={r_val:.4f}")
        cluster_dfs[label] = (cl, reps)

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nPlotting …")
    plot_method_comparison(scores, baseline_r)
    plot_rf_comparison(comparison, baseline_r)
    plot_pairwise_scatter(scores)

    for label, (cl, _) in cluster_dfs.items():
        plot_cluster_heatmap(X, cl, label, label)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print("SUMMARY")
    print(f"  Baseline (all {len(feat_names)} features): r={baseline_r:.4f}")
    for k, v in comparison.items():
        if k.startswith("All"): continue
        delta = v - baseline_r
        print(f"  {k.replace(chr(10),' '):<30}: r={v:.4f}  Δ={delta:+.4f}")
    print(f"{'='*62}")
    print(f"\nAll outputs saved to: {OUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
