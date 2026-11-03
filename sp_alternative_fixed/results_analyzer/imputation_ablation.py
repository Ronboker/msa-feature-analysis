"""
Imputation-based ablation: instead of zeroing a feature, replace it with
its training mean (the mean of its rank-scaled values ≈ 0.5).

Why imputation is better than zeroing:
  Zero ablation   → sets feature to 0   (minimum rank = very unusual)
  Imputation      → sets feature to mean (median rank = maximally uninformative)
  Imputation sends a "you know nothing about this feature" signal without
  injecting an extreme out-of-distribution value.

delta_i = r_imputed_i − baseline_r
Negative delta = feature carries real signal (its removal hurts).
Positive delta = feature was adding noise (its removal helps).

Outputs:
  ablation_output/imputation_ablation_results.csv
  ablation_output/imputation_vs_zero_scatter.png
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler, _load_model

FEATURES_23410  = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
FEATURES_348262 = PROJECT_ROOT / "example_data" / "features" / "features_348262.csv"
MODEL_PATH      = PROJECT_ROOT / "dl_model/input/orthomam_model2/regressor_model_0_mode1_dseq_from_true.keras"
SCALER_PATH     = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
ABL_CSV         = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "ablation_summary.csv"
UNIFIED_CSV     = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "unified_scores.csv"
OUT_DIR         = PROJECT_ROOT / "results_analyzer" / "ablation_output"
TRUE_SCORE      = "dseq_from_true"


def load_family(csv_path: Path, scaler, base_cfg: dict):
    try:
        df_raw = read_features(str(csv_path))
        if len(df_raw) < 2:
            return None, None
        cfg = DataConfig(**{**base_cfg, "features_file": str(csv_path)})
        df  = DatasetPreprocessor(cfg).preprocess(df_raw)
        if TRUE_SCORE not in df.columns:
            return None, None
        X = scaler.transform(df).astype("float32")
        y = df[TRUE_SCORE].values.astype("float32")
        return X, y
    except Exception as e:
        print(f"  Skipping {csv_path.name}: {e}")
        return None, None


def main():
    # ── Load scaler + model ───────────────────────────────────────────────────
    scaler     = _load_scaler(str(SCALER_PATH), "rank")
    feat_names = list(scaler.feature_names)
    n_feat     = len(feat_names)

    base_cfg = dict(true_score_name=TRUE_SCORE, test_size=0.0, predict_mode=True,
                    features_file=str(FEATURES_23410))

    print("Loading features...")
    X_parts, y_parts = [], []
    for path in [FEATURES_23410, FEATURES_348262]:
        X, y = load_family(path, scaler, base_cfg)
        if X is not None:
            X_parts.append(X); y_parts.append(y)
            print(f"  {path.name}: {len(y)} samples")
    X_all = np.concatenate(X_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    print(f"  Total: {X_all.shape[0]} samples | {n_feat} features")

    print("Loading model...")
    model = _load_model(str(MODEL_PATH))

    # ── Baseline ──────────────────────────────────────────────────────────────
    y_base     = model.predict(X_all, verbose=0).flatten()
    baseline_r, _ = pearsonr(y_all, y_base)
    print(f"Baseline Pearson r = {baseline_r:.4f}")

    # ── Per-feature column means (in scaled space) ────────────────────────────
    col_means = X_all.mean(axis=0)   # shape (153,)
    print(f"Column mean range: [{col_means.min():.3f}, {col_means.max():.3f}]  "
          f"(rank scaler → expected ≈ 0.5)")

    # ── Imputation ablation ───────────────────────────────────────────────────
    print(f"\nRunning imputation ablation ({n_feat} features)...")
    imp_rows = []
    for i, feat in enumerate(feat_names):
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{n_feat}")
        X_imp = X_all.copy()
        X_imp[:, i] = col_means[i]      # replace column with its mean
        y_pred = model.predict(X_imp, verbose=0).flatten()
        r, _   = pearsonr(y_all, y_pred)
        imp_rows.append({
            "feature_name":    feat,
            "r_imputed":       r,
            "delta_imputation": r - baseline_r,
            "col_mean":        col_means[i],
        })

    imp_df = pd.DataFrame(imp_rows)

    # ── Load zero-ablation results for comparison ─────────────────────────────
    abl_df  = pd.read_csv(ABL_CSV)
    uni_df  = pd.read_csv(UNIFIED_CSV)

    merged = (imp_df
              .merge(abl_df[["feature_name","delta","pearson_r"]],
                     on="feature_name", how="left")
              .rename(columns={"delta": "delta_zero", "pearson_r": "r_zero"}))
    merged = merged.merge(uni_df[["feature_name","agreement","unified_score"]],
                          on="feature_name", how="left")

    # Ranks: most negative delta = most important → rank 1
    merged["rank_zero"]       = merged["delta_zero"].rank(ascending=True).astype(int)
    merged["rank_imputation"] = merged["delta_imputation"].rank(ascending=True).astype(int)
    merged["rank_change"]     = (merged["rank_imputation"] - merged["rank_zero"]).astype(int)
    merged["abs_rank_change"] = merged["rank_change"].abs()

    # Sort by imputation importance
    merged = merged.sort_values("delta_imputation").reset_index(drop=True)
    merged.to_csv(OUT_DIR / "imputation_ablation_results.csv", index=False)
    print("Saved: imputation_ablation_results.csv")

    # ── Rank correlations ────────────────────────────────────────────────────
    r_pearson, _ = pearsonr(merged["delta_zero"],       merged["delta_imputation"])
    r_spearman,_ = spearmanr(merged["rank_zero"],       merged["rank_imputation"])
    print(f"\n── Ranking agreement: zero vs imputation ablation ──────────────")
    print(f"  Pearson  r (deltas):        {r_pearson:.4f}")
    print(f"  Spearman r (rank order):    {r_spearman:.4f}")

    # ── Top 10 most important by imputation ───────────────────────────────────
    print(f"\n── Top 10 most important (imputation) ──────────────────────────")
    top10 = merged.head(10)
    print(f"{'Feature':<48} {'Δ_imp':>8}  {'Δ_zero':>8}  {'Δrank':>7}  {'Group'}")
    print("─" * 95)
    for _, row in top10.iterrows():
        print(f"{row['feature_name']:<48} {row['delta_imputation']:>8.5f}  "
              f"{row['delta_zero']:>8.5f}  {row['rank_change']:>+7}  {row['agreement']}")

    print(f"\n── 26 consensus_noisy features (imputation verdict) ────────────")
    noisy = merged[merged["agreement"] == "consensus_noisy"].sort_values("delta_imputation")
    print(f"{'Feature':<48} {'Δ_imp':>8}  {'Δ_zero':>8}  {'Δrank':>7}")
    print("─" * 75)
    for _, row in noisy.iterrows():
        verdict = "still noisy" if row["delta_imputation"] > -0.001 else "now looks important"
        print(f"{row['feature_name']:<48} {row['delta_imputation']:>8.5f}  "
              f"{row['delta_zero']:>8.5f}  {row['rank_change']:>+7}   {verdict}")

    print(f"\n── Biggest rank changes (method disagreement) ──────────────────")
    big_changes = merged.nlargest(10, "abs_rank_change")
    for _, row in big_changes.iterrows():
        print(f"  {row['feature_name']:<48} rank_change={row['rank_change']:>+5}  "
              f"Δimp={row['delta_imputation']:>8.5f}  Δzero={row['delta_zero']:>8.5f}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    GROUP_COLOR = {
        "consensus_important": "#1a7a4a",
        "consensus_noisy":     "#e74c3c",
        "split":               "#f39c12",
        "contradiction":       "#8e44ad",
    }
    GROUP_SIZE = {
        "consensus_important": 80,
        "consensus_noisy":     80,
        "split":               20,
        "contradiction":       20,
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # ── Panel 1: scatter delta_zero vs delta_imputation ──────────────────────
    ax = axes[0]
    for grp in ["split", "contradiction", "consensus_noisy", "consensus_important"]:
        sub = merged[merged["agreement"] == grp]
        ax.scatter(sub["delta_zero"], sub["delta_imputation"],
                   color=GROUP_COLOR[grp], s=GROUP_SIZE[grp],
                   alpha=0.75, zorder=3 if grp.startswith("consensus") else 1,
                   label=f"{grp} (n={len(sub)})")

    # Label the 22 important features
    for _, row in merged[merged["agreement"] == "consensus_important"].iterrows():
        ax.annotate(row["feature_name"].replace("_", "\n"),
                    (row["delta_zero"], row["delta_imputation"]),
                    fontsize=5.5, xytext=(4, 2), textcoords="offset points",
                    color="#1a7a4a", alpha=0.9)

    xlim = max(abs(merged["delta_zero"].min()), abs(merged["delta_zero"].max())) * 1.1
    ylim = max(abs(merged["delta_imputation"].min()), abs(merged["delta_imputation"].max())) * 1.1
    lim  = max(xlim, ylim)
    ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=0.9, alpha=0.4, label="Perfect agreement")
    ax.axhline(0, color="gray", linewidth=0.6, alpha=0.4)
    ax.axvline(0, color="gray", linewidth=0.6, alpha=0.4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-ylim, ylim)
    ax.set_xlabel("Δr  zero ablation  (feature → 0)", fontsize=11)
    ax.set_ylabel("Δr  imputation ablation  (feature → mean)", fontsize=11)
    ax.set_title(
        f"Zero vs Imputation ablation\n"
        f"Pearson r = {r_pearson:.3f}  |  Spearman ρ = {r_spearman:.3f}",
        fontsize=12,
    )
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.2)

    # ── Panel 2: rank change bar for top 20 most changed ─────────────────────
    ax2 = axes[1]
    top_changed = merged.nlargest(20, "abs_rank_change").sort_values("rank_change")
    colors_bar  = [GROUP_COLOR.get(g, "#888888") for g in top_changed["agreement"]]
    bars = ax2.barh(range(len(top_changed)), top_changed["rank_change"],
                    color=colors_bar, alpha=0.8, height=0.7)
    ax2.axvline(0, color="black", linewidth=1)
    ax2.set_yticks(range(len(top_changed)))
    ax2.set_yticklabels(top_changed["feature_name"], fontsize=8)
    ax2.set_xlabel("Rank change  (imputation rank − zero rank)\nPositive = ranked more important by imputation",
                   fontsize=10)
    ax2.set_title("Top 20 features with biggest rank shift\nbetween zero and imputation ablation", fontsize=12)
    ax2.grid(axis="x", alpha=0.2)

    legend_handles = [mpatches.Patch(color=c, label=k) for k, c in GROUP_COLOR.items()]
    ax2.legend(handles=legend_handles, fontsize=8, loc="lower right")

    plt.suptitle(
        f"Ablation method comparison: feature zeroing vs mean imputation\n"
        f"153 features  |  baseline r = {baseline_r:.4f}  |  "
        f"Rank correlation: Spearman ρ = {r_spearman:.3f}",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "imputation_vs_zero_scatter.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: imputation_vs_zero_scatter.png")

    # ── Noisy feature verdict summary ─────────────────────────────────────────
    noisy_still    = (noisy["delta_imputation"] > -0.001).sum()
    noisy_flipped  = (noisy["delta_imputation"] <= -0.001).sum()
    important_rank = merged[merged["agreement"] == "consensus_important"]["rank_imputation"]
    print(f"\n{'='*55}")
    print(f"SUMMARY")
    print(f"{'='*55}")
    print(f"Ranking correlation (Spearman ρ):    {r_spearman:.4f}")
    print(f"Ranking correlation (Pearson r):     {r_pearson:.4f}")
    print(f"\n26 consensus_noisy features:")
    print(f"  Still look noisy (Δimp > -0.001):      {noisy_still}/26")
    print(f"  Now look important (Δimp ≤ -0.001):    {noisy_flipped}/26")
    print(f"\n22 consensus_important features:")
    print(f"  Median rank by imputation:  {important_rank.median():.0f}/153")
    print(f"  All ranked in top 50?       {'Yes' if (important_rank <= 50).all() else 'No'}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
