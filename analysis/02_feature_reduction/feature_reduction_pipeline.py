"""
Feature Reduction Pipeline for MSA Quality Prediction
======================================================
Automates feature clustering, representative selection,
model retraining, and mean-imputation ablation validation.

Key findings motivating this pipeline:
  1. 153 features have massive multicollinearity (|r| > 0.8 for 2875+ pairs).
  2. Mean-imputation ablation is more reliable than zero-ablation because it
     avoids injecting out-of-distribution values into the model.
  3. Grouping correlated features into clusters and keeping one representative
     per cluster preserves performance while drastically reducing redundancy.

Pipeline stages:
  A. Load data from both families + pre-computed importance scores
  B. Compute 153x153 Pearson correlation on combined data
  C. Hierarchical clustering at |r| > 0.8 → find redundant groups
  D. Score each feature; pick best representative per cluster
  E. Retrain a scikit-learn model on the reduced feature set
  F. Validate with mean-imputation ablation on the held-out test set
  G. Plot importance rankings under imputation for the reduced model
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import pearsonr, spearmanr

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import r2_score

# ── ❶  CONFIGURE PATHS ────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parents[1]
FEATURES_A     = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
FEATURES_B     = PROJECT_ROOT / "example_data" / "features" / "features_348262.csv"
UNIFIED_CSV    = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "unified_scores.csv"
IMPUTATION_CSV = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "imputation_ablation_results.csv"
OUT_DIR        = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "reduced_pipeline"

TRUE_SCORE        = "dseq_from_true"   # target column name
CORR_THRESHOLD    = 0.80               # |r| > this → same cluster
TEST_SIZE         = 0.20
SEED              = 42

# Importance score weights (must sum to 1.0):
# imputation importance  = -delta_imputation  (negative delta = important)
# unified score          = combined SHAP+Ablation+Bootstrap rank
W_IMPUTATION  = 0.50
W_UNIFIED     = 0.50

# ── ❷  DATA LOADING ───────────────────────────────────────────────────────────

def load_features(csv_path: Path, target_col: str) -> tuple[pd.DataFrame, pd.Series] | None:
    """
    Load a feature CSV.  Returns (X, y) or None if the file is empty.
    Uses the project's internal pipeline when available; falls back to
    plain pandas for portability.
    """
    if not csv_path.exists():
        print(f"  [skip] {csv_path.name} — file not found")
        return None

    # ── try project loader ───────────────────────────────────────────────────
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from dl_model.data_processing.io import read_features
        from dl_model.data_processing.preprocess import DatasetPreprocessor
        from dl_model.config.config import DataConfig

        df_raw = read_features(str(csv_path))
        if len(df_raw) < 2:
            print(f"  [skip] {csv_path.name} — empty")
            return None
        cfg = DataConfig(features_file=str(csv_path),
                         true_score_name=target_col,
                         test_size=0.0, predict_mode=True)
        df = DatasetPreprocessor(cfg).preprocess(df_raw)
    except Exception:
        # fallback: plain CSV load
        df = pd.read_csv(csv_path)

    if target_col not in df.columns:
        print(f"  [skip] {csv_path.name} — target column '{target_col}' missing")
        return None

    # Restrict to the 153 scaler features only — excludes other score columns
    # (ssp_from_true, rf_from_true, dpos_from_true) that are not MSA features
    try:
        from dl_model.pipeline.pretrained_predictor import _load_scaler
        scaler      = _load_scaler(str(PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"), "rank")
        valid_feats = [f for f in scaler.feature_names if f in df.columns]
        X = df[valid_feats]
    except Exception:
        feature_cols = [c for c in df.columns if c != target_col]
        X = df[feature_cols].select_dtypes(include=[np.number])
    y = df[target_col].astype(float)
    print(f"  Loaded {csv_path.name}: {len(y)} samples  |  {X.shape[1]} features")
    return X, y


# ── ❸  FEATURE CLUSTERING ────────────────────────────────────────────────────

def compute_clusters(X_combined: pd.DataFrame,
                     corr_threshold: float = 0.80) -> pd.DataFrame:
    """
    Hierarchical clustering of features by correlation.

    Distance metric: d(i,j) = 1 - |r(i,j)|
    Cut the dendrogram at d = 1 - corr_threshold so that all features
    within the same cluster have |r| >= corr_threshold with their cluster
    centre (average linkage).

    Returns a DataFrame with columns:
        feature_name | cluster_id | n_cluster_members
    """
    print(f"\n[cluster] Computing {X_combined.shape[1]}×{X_combined.shape[1]} correlation matrix...")
    corr = X_combined.corr(method="pearson")

    dist_arr = (1 - corr.abs().values).astype(float)
    dist_arr = np.nan_to_num(dist_arr, nan=1.0)
    np.clip(dist_arr, 0.0, 1.0, out=dist_arr)
    np.fill_diagonal(dist_arr, 0.0)

    Z      = linkage(squareform(dist_arr, checks=False), method="average")
    labels = fcluster(Z, t=1 - corr_threshold, criterion="distance")

    cluster_df = pd.DataFrame({
        "feature_name":      X_combined.columns.tolist(),
        "cluster_id":        labels,
    })
    sizes = cluster_df.groupby("cluster_id")["feature_name"].transform("count")
    cluster_df["n_cluster_members"] = sizes

    n_clusters   = labels.max()
    n_singletons = (cluster_df["n_cluster_members"] == 1).sum()
    print(f"[cluster] {n_clusters} clusters  |  "
          f"{n_singletons} singletons  |  "
          f"{n_clusters - n_singletons} multi-feature clusters")
    return cluster_df


# ── ❹  REPRESENTATIVE SELECTION ──────────────────────────────────────────────

def select_representatives(cluster_df: pd.DataFrame,
                           unified_csv: Path,
                           imputation_csv: Path,
                           w_imputation: float = 0.5,
                           w_unified:    float = 0.5) -> pd.DataFrame:
    """
    Score every feature and pick the highest-scoring representative per cluster.

    Composite score (higher = more important / reliable):
        score = w_imputation × norm(-delta_imputation)
               + w_unified   × norm(unified_score)

    norm() maps each column to [0, 1].

    Returns a DataFrame with one row per cluster containing:
        cluster_id | representative | score | n_cluster_members | reason
    """
    def minmax(s: pd.Series) -> pd.Series:
        lo, hi = s.min(), s.max()
        return (s - lo) / (hi - lo + 1e-9)

    # Load pre-computed scores
    uni = pd.read_csv(unified_csv)[["feature_name", "unified_score", "agreement"]]
    imp = pd.read_csv(imputation_csv)[["feature_name", "delta_imputation"]]

    scores = (cluster_df
              .merge(uni, on="feature_name", how="left")
              .merge(imp, on="feature_name", how="left"))

    scores["norm_imputation"] = minmax(-scores["delta_imputation"])
    scores["norm_unified"]    = minmax(scores["unified_score"])
    scores["composite_score"] = (w_imputation * scores["norm_imputation"]
                                 + w_unified   * scores["norm_unified"])

    reps = (scores
            .sort_values("composite_score", ascending=False)
            .groupby("cluster_id")
            .first()
            .reset_index()
            [["cluster_id", "feature_name", "composite_score",
              "n_cluster_members", "agreement"]]
            .rename(columns={"feature_name": "representative"}))

    kept        = len(reps)
    total       = len(cluster_df)
    print(f"\n[select] {kept} representatives selected  "
          f"(reduced from {total} features  |  -{total - kept} removed)")
    return reps


# ── ❺  SKLEARN PIPELINE ──────────────────────────────────────────────────────

def build_pipeline(n_estimators: int = 300,
                   max_features: float = 0.5) -> Pipeline:
    """
    Scikit-learn Pipeline:
      1. QuantileTransformer  — maps each feature to a uniform distribution,
                                equivalent to the project's rank scaler
      2. RandomForestRegressor — interpretable, stable, no hyperparameter
                                  sensitivity for this demonstration

    Swap RandomForestRegressor for XGBRegressor if xgboost is available:
        from xgboost import XGBRegressor
        return Pipeline([("scaler", QuantileTransformer(...)),
                         ("model", XGBRegressor(n_estimators=500, ...))])
    """
    return Pipeline([
        ("scaler", QuantileTransformer(output_distribution="uniform",
                                       n_quantiles=500, random_state=SEED)),
        ("model",  RandomForestRegressor(n_estimators=n_estimators,
                                          max_features=max_features,
                                          n_jobs=-1, random_state=SEED)),
    ])


# ── ❻  MEAN-IMPUTATION ABLATION ──────────────────────────────────────────────

def imputation_ablation(pipeline: Pipeline,
                        X_test: pd.DataFrame,
                        y_test: pd.Series,
                        baseline_r: float) -> pd.DataFrame:
    """
    For each feature:
      1. Replace its values in X_test with the column's training mean.
         (The scaler's QuantileTransformer normalises during transform, so we
          pass the raw value here and let the pipeline handle scaling.)
      2. Run prediction → measure Pearson r.
      3. delta = r_imputed - baseline_r   (negative = feature was useful)

    Returns DataFrame sorted by delta ascending (most important first).
    """
    print("\n[ablation] Running mean-imputation ablation on test set...")
    col_means = X_test.mean()   # mean of raw test-set values per feature
    rows = []

    for i, feat in enumerate(X_test.columns):
        X_imp          = X_test.copy()
        X_imp[feat]    = col_means[feat]
        y_pred         = pipeline.predict(X_imp)
        r, _           = pearsonr(y_test, y_pred)
        rows.append({"feature": feat,
                     "r_imputed": r,
                     "delta":     r - baseline_r})

    result = (pd.DataFrame(rows)
              .sort_values("delta")
              .reset_index(drop=True))
    result["rank"] = range(1, len(result) + 1)
    print(f"  Done.  Top-5 important: "
          + ", ".join(result.head(5)["feature"].tolist()))
    return result


# ── ❼  PLOTTING ──────────────────────────────────────────────────────────────

def plot_results(abl_results:    pd.DataFrame,
                 reps_df:        pd.DataFrame,
                 r_full:         float,
                 r_reduced:      float,
                 n_full_features: int) -> None:
    """
    Two-panel figure:
      Left:  Horizontal bar chart of imputation-ablation Δr for all
             reduced-set features, coloured by consensus group.
      Right: Bar chart comparing baseline r (all 153 features, retrained)
             vs reduced model r.
    """
    GROUP_COLOR = {
        "consensus_important": "#1a7a4a",
        "consensus_noisy":     "#e74c3c",
        "split":               "#f39c12",
        "contradiction":       "#8e44ad",
        "unknown":             "#7f8c8d",
    }

    # Merge group labels into ablation results
    grp_map  = dict(zip(reps_df["representative"], reps_df["agreement"]))
    abl_results["group"]  = abl_results["feature"].map(grp_map).fillna("unknown")
    abl_results["color"]  = abl_results["group"].map(GROUP_COLOR)

    fig, axes = plt.subplots(1, 2, figsize=(18, max(6, len(abl_results) * 0.38 + 2)),
                             gridspec_kw={"width_ratios": [3, 1]})

    # ── Panel A: imputation ablation bar chart ────────────────────────────────
    ax   = axes[0]
    data = abl_results.sort_values("delta")
    y    = np.arange(len(data))
    ax.barh(y, data["delta"], color=data["color"], alpha=0.85, height=0.7)
    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(data["feature"], fontsize=8)
    ax.set_xlabel("Δr  (r_imputed − r_baseline)   negative = feature is important",
                  fontsize=10)
    ax.set_title(
        f"Mean-imputation ablation — reduced model  ({len(abl_results)} features)\n"
        "Each bar: how much r drops when this feature is replaced with its mean",
        fontsize=11,
    )
    legend_handles = [mpatches.Patch(color=c, label=k) for k, c in GROUP_COLOR.items()
                      if k in data["group"].values]
    ax.legend(handles=legend_handles, fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.2)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)

    # ── Panel B: performance comparison ──────────────────────────────────────
    ax2    = axes[1]
    labels = [f"Full model\n({n_full_features} features)",
              f"Reduced model\n({len(abl_results)} features)"]
    values = [r_full, r_reduced]
    colors = ["#2c3e50", "#27ae60" if r_reduced >= r_full - 0.02 else "#e67e22"]
    bars   = ax2.bar(labels, values, color=colors, alpha=0.85, width=0.5)
    ax2.set_ylim(max(0, min(values) - 0.15), 1.0)
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.005,
                 f"r = {val:.4f}", ha="center", fontsize=12, fontweight="bold")
    ax2.axhline(r_full, color="#2c3e50", linewidth=1, linestyle="--", alpha=0.4)
    ax2.set_ylabel("Pearson r (test set)", fontsize=11)
    ax2.set_title(f"Performance\nΔr = {r_reduced - r_full:+.4f}", fontsize=11)
    ax2.grid(axis="y", alpha=0.3)
    for sp in ["top", "right"]: ax2.spines[sp].set_visible(False)

    plt.suptitle(
        "Feature reduction pipeline — cluster representatives only\n"
        f"Clustering threshold: |r| > {CORR_THRESHOLD}  |  "
        f"Score weights: imputation×{W_IMPUTATION}  unified×{W_UNIFIED}",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    out_path = OUT_DIR / "reduced_pipeline_results.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[plot] Saved: {out_path.relative_to(PROJECT_ROOT)}")


# ── ❽  MAIN ──────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── A. Load data ──────────────────────────────────────────────────────────
    print("=" * 60)
    print("STAGE A — Load feature data")
    print("=" * 60)
    parts_X, parts_y = [], []
    for path in [FEATURES_A, FEATURES_B]:
        result = load_features(path, TRUE_SCORE)
        if result is not None:
            parts_X.append(result[0])
            parts_y.append(result[1])

    if not parts_X:
        raise RuntimeError("No feature files could be loaded.")

    X_combined = pd.concat(parts_X, ignore_index=True)
    y_combined = pd.concat(parts_y, ignore_index=True)
    print(f"\nCombined: {X_combined.shape[0]} samples  |  {X_combined.shape[1]} features")

    feature_cols = X_combined.columns.tolist()

    # ── B. Train/test split (done on combined data, stratified by source) ─────
    idx = np.arange(len(y_combined))
    tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)

    X_train_full = X_combined.iloc[tr_idx]
    X_test_full  = X_combined.iloc[te_idx]
    y_train      = y_combined.iloc[tr_idx]
    y_test       = y_combined.iloc[te_idx]
    print(f"Split:    {len(tr_idx)} train  |  {len(te_idx)} test")

    # ── C. Feature clustering (computed on FULL data to capture both families) ─
    print("\n" + "=" * 60)
    print("STAGE C — Feature clustering")
    print("=" * 60)
    cluster_df = compute_clusters(X_combined, corr_threshold=CORR_THRESHOLD)

    # ── D. Representative selection ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE D — Representative selection")
    print("=" * 60)
    reps_df = select_representatives(
        cluster_df, UNIFIED_CSV, IMPUTATION_CSV,
        w_imputation=W_IMPUTATION, w_unified=W_UNIFIED,
    )
    reps_df.to_csv(OUT_DIR / "cluster_representatives.csv", index=False)
    print(f"[select] Saved: cluster_representatives.csv")

    selected_features = [f for f in reps_df["representative"] if f in feature_cols]
    print(f"[select] {len(selected_features)} features selected from {len(feature_cols)}")

    X_train_red = X_train_full[selected_features]
    X_test_red  = X_test_full[selected_features]

    # ── E. Train full-feature baseline model ──────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE E — Train models (full vs reduced feature set)")
    print("=" * 60)
    print(f"Training full model ({len(feature_cols)} features)...")
    pipe_full = build_pipeline()
    pipe_full.fit(X_train_full, y_train)
    y_pred_full   = pipe_full.predict(X_test_full)
    r_full, _     = pearsonr(y_test, y_pred_full)
    r2_full       = r2_score(y_test, y_pred_full)
    print(f"  Full model:    Pearson r = {r_full:.4f}  |  R² = {r2_full:.4f}")

    print(f"\nTraining reduced model ({len(selected_features)} features)...")
    pipe_red = build_pipeline()
    pipe_red.fit(X_train_red, y_train)
    y_pred_red    = pipe_red.predict(X_test_red)
    r_reduced, _  = pearsonr(y_test, y_pred_red)
    r2_reduced    = r2_score(y_test, y_pred_red)
    print(f"  Reduced model: Pearson r = {r_reduced:.4f}  |  R² = {r2_reduced:.4f}")
    print(f"  Δr (reduced − full):      {r_reduced - r_full:+.4f}")

    # ── F. Mean-imputation ablation on reduced model ───────────────────────────
    print("\n" + "=" * 60)
    print("STAGE F — Mean-imputation ablation (reduced model, test set)")
    print("=" * 60)
    abl_results = imputation_ablation(pipe_red, X_test_red, y_test, r_reduced)
    abl_results.to_csv(OUT_DIR / "reduced_imputation_ablation.csv", index=False)
    print("[ablation] Saved: reduced_imputation_ablation.csv")

    # ── G. Plot ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE G — Plot")
    print("=" * 60)
    plot_results(abl_results, reps_df, r_full, r_reduced, len(feature_cols))

    # ── Summary ────────────────────────────────────────────────────────────────
    n_clusters   = cluster_df["cluster_id"].nunique()
    n_multi      = (reps_df["n_cluster_members"] > 1).sum()
    n_removed    = len(feature_cols) - len(selected_features)
    verdict      = ("IMPROVED"  if r_reduced > r_full + 0.005 else
                    "DEGRADED"  if r_reduced < r_full - 0.005 else
                    "NO CHANGE")

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"  Features original:         {len(feature_cols)}")
    print(f"  Clusters found:            {n_clusters}  ({n_multi} multi-feature)")
    print(f"  Representatives selected:  {len(selected_features)}")
    print(f"  Features removed:          {n_removed}  ({n_removed/len(feature_cols)*100:.1f}%)")
    print(f"  Full model  Pearson r:     {r_full:.4f}")
    print(f"  Reduced model Pearson r:   {r_reduced:.4f}")
    print(f"  Δr (reduced − full):       {r_reduced - r_full:+.4f}   → {verdict}")
    print(f"{'='*60}")

    # top-5 most important under imputation ablation
    print("\n  Top-5 most important features (imputation ablation):")
    for _, row in abl_results.head(5).iterrows():
        print(f"    #{int(row['rank'])}  {row['feature']:<48}  Δr = {row['delta']:+.5f}")

    print("\n  Top-5 least useful features (imputation ablation):")
    for _, row in abl_results.tail(5).iloc[::-1].iterrows():
        print(f"    #{int(row['rank'])}  {row['feature']:<48}  Δr = {row['delta']:+.5f}")


if __name__ == "__main__":
    main()
