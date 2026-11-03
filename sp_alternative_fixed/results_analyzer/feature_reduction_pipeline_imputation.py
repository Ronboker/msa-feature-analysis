"""
Feature Reduction Pipeline — Mean Imputation Scoring Variant
=============================================================
Identical pipeline to feature_reduction_pipeline.py with one key difference:

  Representative selection uses ONLY mean-imputation ablation delta as the
  scoring criterion, not the combined SHAP/zero-ablation/bootstrap score.

Why: mean-imputation ablation is more reliable than zero-ablation (avoids
out-of-distribution values) and more interpretable than SHAP under high
multicollinearity. Using it as the sole scoring signal gives a cleaner
feature ranking grounded entirely in the imputation-based importance.

Representative = feature with the MOST NEGATIVE delta_imputation
in each cluster (= removing it hurts performance the most = truly important).

The ablation calculation is taken as-is from:
  results_analyzer/ablation_output/imputation_ablation_results.csv
(produced by imputation_ablation.py — not modified here).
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
from scipy.stats import pearsonr

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import r2_score

# ── CONFIGURE ─────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parents[1]
FEATURES_A     = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
FEATURES_B     = PROJECT_ROOT / "example_data" / "features" / "features_348262.csv"
IMPUTATION_CSV = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "imputation_ablation_results.csv"
UNIFIED_CSV    = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "unified_scores.csv"
OUT_DIR        = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "reduced_pipeline_imputation"

TRUE_SCORE     = "dseq_from_true"
CORR_THRESHOLD = 0.80
TEST_SIZE      = 0.20
SEED           = 42


# ── DATA LOADING ──────────────────────────────────────────────────────────────

def load_features(csv_path: Path, target_col: str):
    if not csv_path.exists():
        print(f"  [skip] {csv_path.name} — not found")
        return None
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from dl_model.data_processing.io import read_features
        from dl_model.data_processing.preprocess import DatasetPreprocessor
        from dl_model.config.config import DataConfig
        df_raw = read_features(str(csv_path))
        if len(df_raw) < 2:
            print(f"  [skip] {csv_path.name} — empty")
            return None
        cfg = DataConfig(features_file=str(csv_path), true_score_name=target_col,
                         test_size=0.0, predict_mode=True)
        df  = DatasetPreprocessor(cfg).preprocess(df_raw)
    except Exception:
        df = pd.read_csv(csv_path)
    if target_col not in df.columns:
        print(f"  [skip] {csv_path.name} — target '{target_col}' missing")
        return None
    # Restrict to the 153 scaler features only — excludes other score columns
    # (ssp_from_true, rf_from_true, dpos_from_true) that are not MSA features
    try:
        from dl_model.pipeline.pretrained_predictor import _load_scaler
        scaler      = _load_scaler(str(PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"), "rank")
        valid_feats = [f for f in scaler.feature_names if f in df.columns]
        X = df[valid_feats]
    except Exception:
        X = df.drop(columns=[target_col]).select_dtypes(include=[np.number])
    y = df[target_col].astype(float)
    print(f"  {csv_path.name}: {len(y)} samples | {X.shape[1]} features")
    return X, y


# ── CLUSTERING ────────────────────────────────────────────────────────────────

def compute_clusters(X: pd.DataFrame, threshold: float = 0.80) -> pd.DataFrame:
    print(f"\n[cluster] {X.shape[1]}×{X.shape[1]} Pearson correlation...")
    corr    = X.corr(method="pearson")
    dist    = (1 - corr.abs().values).astype(float)
    dist    = np.nan_to_num(dist, nan=1.0)
    np.clip(dist, 0.0, 1.0, out=dist)
    np.fill_diagonal(dist, 0.0)
    Z       = linkage(squareform(dist, checks=False), method="average")
    labels  = fcluster(Z, t=1 - threshold, criterion="distance")
    df      = pd.DataFrame({"feature_name": X.columns.tolist(), "cluster_id": labels})
    df["n_members"] = df.groupby("cluster_id")["feature_name"].transform("count")
    n_clusters = int(labels.max())
    n_single   = int((df["n_members"] == 1).sum())
    print(f"[cluster] {n_clusters} clusters | {n_single} singletons | "
          f"{n_clusters - n_single} multi-feature clusters")
    return df


# ── REPRESENTATIVE SELECTION — imputation-only scoring ───────────────────────

def select_representatives_imputation(cluster_df: pd.DataFrame,
                                      imputation_csv: Path,
                                      unified_csv: Path) -> pd.DataFrame:
    """
    Score = -delta_imputation  (pre-computed from imputation_ablation.py, unchanged)
    Most negative delta → most important → best representative.
    Ties broken by unified_score (SHAP+ablation+bootstrap combined rank).
    """
    imp = pd.read_csv(imputation_csv)[["feature_name", "delta_imputation"]]
    uni = pd.read_csv(unified_csv)[["feature_name", "unified_score", "agreement"]]

    scores = (cluster_df
              .merge(imp, on="feature_name", how="left")
              .merge(uni, on="feature_name", how="left"))

    # primary sort: most negative delta first (= most important)
    # secondary sort: highest unified_score (breaks ties in neutral clusters)
    scores["imp_score"] = -scores["delta_imputation"]   # higher = more important

    reps = (scores
            .sort_values(["imp_score", "unified_score"], ascending=[False, False])
            .groupby("cluster_id")
            .first()
            .reset_index()
            [["cluster_id", "feature_name", "delta_imputation",
              "imp_score", "n_members", "agreement"]]
            .rename(columns={"feature_name": "representative"}))

    print(f"\n[select] {len(reps)} representatives  "
          f"(removed {len(cluster_df) - len(reps)} redundant features)")
    return reps


# ── SKLEARN PIPELINE ──────────────────────────────────────────────────────────

def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", QuantileTransformer(output_distribution="uniform",
                                       n_quantiles=500, random_state=SEED)),
        ("model",  RandomForestRegressor(n_estimators=300, max_features=0.5,
                                          n_jobs=-1, random_state=SEED)),
    ])


# ── MEAN-IMPUTATION ABLATION (unchanged calculation) ─────────────────────────

def imputation_ablation(pipeline: Pipeline,
                        X_test: pd.DataFrame,
                        y_test: pd.Series,
                        baseline_r: float) -> pd.DataFrame:
    """
    Calculation is identical to imputation_ablation.py:
      For each feature i: replace column i with mean(column i over test set)
      delta_i = pearsonr(y_test, model(X_imputed)) - baseline_r
    """
    col_means = X_test.mean()
    rows = []
    for feat in X_test.columns:
        X_imp       = X_test.copy()
        X_imp[feat] = col_means[feat]
        y_pred      = pipeline.predict(X_imp)
        r, _        = pearsonr(y_test, y_pred)
        rows.append({"feature": feat, "r_imputed": r, "delta": r - baseline_r})
    result = (pd.DataFrame(rows)
              .sort_values("delta")
              .reset_index(drop=True))
    result["rank"] = range(1, len(result) + 1)
    return result


# ── PLOT ──────────────────────────────────────────────────────────────────────

def plot_results(abl: pd.DataFrame,
                 reps: pd.DataFrame,
                 r_full: float,
                 r_reduced: float,
                 n_full: int,
                 precomp_imp: pd.DataFrame) -> None:

    GROUP_COLOR = {
        "consensus_important": "#1a7a4a",
        "consensus_noisy":     "#e74c3c",
        "split":               "#f39c12",
        "contradiction":       "#8e44ad",
        "unknown":             "#7f8c8d",
    }

    grp_map = dict(zip(reps["representative"], reps["agreement"]))
    abl["group"] = abl["feature"].map(grp_map).fillna("unknown")
    abl["color"] = abl["group"].map(GROUP_COLOR)

    fig = plt.figure(figsize=(20, max(8, len(abl) * 0.45 + 4)))
    gs  = fig.add_gridspec(1, 3, width_ratios=[3, 1.5, 1])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # ── Panel A: imputation ablation on new retrained model ──────────────────
    data = abl.sort_values("delta")
    y    = np.arange(len(data))
    ax1.barh(y, data["delta"], color=data["color"], alpha=0.85, height=0.72)
    ax1.axvline(0, color="black", linewidth=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(data["feature"], fontsize=8)
    ax1.set_xlabel("Δr  (negative = feature is important)", fontsize=10)
    ax1.set_title(
        f"Mean-imputation ablation — retrained reduced model\n"
        f"({len(abl)} cluster representatives  |  scoring by imputation delta)",
        fontsize=11,
    )
    legend_handles = [mpatches.Patch(color=c, label=k) for k, c in GROUP_COLOR.items()
                      if k in data["group"].values]
    ax1.legend(handles=legend_handles, fontsize=8, loc="lower right")
    ax1.grid(axis="x", alpha=0.2)
    for sp in ["top", "right"]: ax1.spines[sp].set_visible(False)

    # ── Panel B: compare pre-computed imputation delta vs new model's delta ──
    common = (abl[["feature", "delta"]]
              .rename(columns={"delta": "delta_retrained"})
              .merge(precomp_imp.rename(columns={"delta_imputation": "delta_precomp"}),
                     on="feature", how="inner"))

    r_comp, _ = pearsonr(common["delta_precomp"], common["delta_retrained"])
    colors_pt  = [GROUP_COLOR.get(grp_map.get(f, "unknown"), "#7f8c8d")
                  for f in common["feature"]]
    ax2.scatter(common["delta_precomp"], common["delta_retrained"],
                c=colors_pt, alpha=0.75, s=55, zorder=3)
    lim = max(common[["delta_precomp", "delta_retrained"]].abs().max()) * 1.15
    ax2.plot([-lim, lim], [-lim, lim], "k--", linewidth=0.9, alpha=0.35)
    ax2.axhline(0, color="gray", linewidth=0.5, alpha=0.4)
    ax2.axvline(0, color="gray", linewidth=0.5, alpha=0.4)
    ax2.set_xlabel("Δr pre-computed (DL model, imputation)", fontsize=9)
    ax2.set_ylabel("Δr retrained model (RF, imputation)", fontsize=9)
    ax2.set_title(f"Pre-computed vs retrained\nimputation delta  (r={r_comp:.3f})", fontsize=10)
    ax2.grid(alpha=0.2)
    for sp in ["top", "right"]: ax2.spines[sp].set_visible(False)

    # ── Panel C: performance bar ───────────────────────────────────────────────
    ax3.bar([f"Full\n({n_full})", f"Reduced\n({len(abl)})"],
            [r_full, r_reduced],
            color=["#2c3e50", "#27ae60" if r_reduced >= r_full - 0.02 else "#e67e22"],
            width=0.5, alpha=0.87)
    ax3.set_ylim(max(0, min(r_full, r_reduced) - 0.15), 1.0)
    for val, x in zip([r_full, r_reduced], [0, 1]):
        ax3.text(x, val + 0.005, f"r={val:.4f}", ha="center",
                 fontsize=11, fontweight="bold")
    ax3.axhline(r_full, color="#2c3e50", linewidth=1, linestyle="--", alpha=0.4)
    ax3.set_ylabel("Pearson r (test set)", fontsize=10)
    ax3.set_title(f"Performance\nΔr = {r_reduced - r_full:+.4f}", fontsize=10)
    ax3.grid(axis="y", alpha=0.3)
    for sp in ["top", "right"]: ax3.spines[sp].set_visible(False)

    plt.suptitle(
        "Feature reduction pipeline — imputation-only scoring\n"
        f"Cluster threshold |r| > {CORR_THRESHOLD}  |  "
        f"Representative = most negative imputation delta per cluster",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "reduced_imputation_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("[plot] Saved: reduced_imputation_results.png")


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # A. Load data
    print("=" * 60)
    print("STAGE A — Load data")
    print("=" * 60)
    parts_X, parts_y = [], []
    for p in [FEATURES_A, FEATURES_B]:
        res = load_features(p, TRUE_SCORE)
        if res:
            parts_X.append(res[0]); parts_y.append(res[1])

    X_all = pd.concat(parts_X, ignore_index=True)
    y_all = pd.concat(parts_y, ignore_index=True)
    print(f"Combined: {X_all.shape[0]} samples | {X_all.shape[1]} features")

    tr_idx, te_idx = train_test_split(np.arange(len(y_all)),
                                       test_size=TEST_SIZE, random_state=SEED)
    X_tr, X_te = X_all.iloc[tr_idx], X_all.iloc[te_idx]
    y_tr, y_te = y_all.iloc[tr_idx], y_all.iloc[te_idx]

    # B. Cluster
    print("\n" + "=" * 60)
    print("STAGE B — Clustering")
    print("=" * 60)
    cluster_df = compute_clusters(X_all, CORR_THRESHOLD)

    # C. Select representatives using imputation delta (pre-computed, unchanged)
    print("\n" + "=" * 60)
    print("STAGE C — Representative selection (imputation scoring)")
    print("=" * 60)
    reps = select_representatives_imputation(cluster_df, IMPUTATION_CSV, UNIFIED_CSV)
    reps.to_csv(OUT_DIR / "imputation_cluster_reps.csv", index=False)

    selected = [f for f in reps["representative"] if f in X_all.columns]
    print(f"[select] {len(selected)} features kept from {X_all.shape[1]}")

    X_tr_red, X_te_red = X_tr[selected], X_te[selected]

    # D. Train both models
    print("\n" + "=" * 60)
    print("STAGE D — Train")
    print("=" * 60)
    print(f"Full model ({X_all.shape[1]} features)...")
    pipe_full = build_pipeline()
    pipe_full.fit(X_tr, y_tr)
    r_full, _ = pearsonr(y_te, pipe_full.predict(X_te))
    print(f"  Pearson r = {r_full:.4f}  |  R² = {r2_score(y_te, pipe_full.predict(X_te)):.4f}")

    print(f"Reduced model ({len(selected)} features)...")
    pipe_red = build_pipeline()
    pipe_red.fit(X_tr_red, y_tr)
    r_red, _  = pearsonr(y_te, pipe_red.predict(X_te_red))
    print(f"  Pearson r = {r_red:.4f}  |  R² = {r2_score(y_te, pipe_red.predict(X_te_red)):.4f}")
    print(f"  Δr = {r_red - r_full:+.4f}")

    # E. Imputation ablation on reduced model (same calculation as imputation_ablation.py)
    print("\n" + "=" * 60)
    print("STAGE E — Mean-imputation ablation (same calculation, new model)")
    print("=" * 60)
    abl = imputation_ablation(pipe_red, X_te_red, y_te, r_red)
    abl.to_csv(OUT_DIR / "imputation_ablation_reduced.csv", index=False)
    print(f"[ablation] Saved: imputation_ablation_reduced.csv")

    # F. Compare with pre-computed DL-model imputation results
    precomp = pd.read_csv(IMPUTATION_CSV)[["feature_name", "delta_imputation"]]
    precomp = precomp.rename(columns={"feature_name": "feature"})

    # G. Plot
    print("\n" + "=" * 60)
    print("STAGE F — Plot")
    print("=" * 60)
    plot_results(abl, reps, r_full, r_red, X_all.shape[1], precomp)

    # Summary
    verdict = ("IMPROVED"  if r_red > r_full + 0.005 else
               "DEGRADED"  if r_red < r_full - 0.005 else "NO CHANGE")

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"  Features original:         {X_all.shape[1]}")
    print(f"  Representatives selected:  {len(selected)}  (scoring: imputation delta)")
    print(f"  Features removed:          {X_all.shape[1] - len(selected)}"
          f"  ({(X_all.shape[1]-len(selected))/X_all.shape[1]*100:.1f}%)")
    print(f"  Full model  Pearson r:     {r_full:.4f}")
    print(f"  Reduced model Pearson r:   {r_red:.4f}   → {verdict}")
    print(f"  Δr:                        {r_red - r_full:+.4f}")
    print(f"\n  Top-5 most important (imputation ablation, reduced model):")
    for _, row in abl.head(5).iterrows():
        print(f"    #{int(row['rank'])}  {row['feature']:<48}  Δr = {row['delta']:+.5f}")
    print(f"\n  Top-5 least useful:")
    for _, row in abl.tail(5).iloc[::-1].iterrows():
        print(f"    #{int(row['rank'])}  {row['feature']:<48}  Δr = {row['delta']:+.5f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
