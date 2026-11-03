"""
Standalone experiment: 31 cluster representatives vs 153 features.

READ-ONLY — does not modify any project files.

Method:
  - Load existing cluster_assignments.csv (one representative per cluster = best z_combined)
  - Load features + pretrained model + scaler (unchanged)
  - Run inference twice:
      (a) baseline: all 153 features
      (b) reduced:  only the 31 cluster representatives (rest zeroed out)
  - Compare Pearson r, MAE, rank correlation
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler, _load_model

FEATURES_CSV   = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
MODEL_PATH     = PROJECT_ROOT / "dl_model/input/orthomam_model2/regressor_model_0_mode1_dseq_from_true.keras"
SCALER_PATH    = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
CLUSTER_CSV    = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "cluster_assignments.csv"
OUT_DIR        = PROJECT_ROOT / "results_analyzer" / "ablation_output"
TRUE_SCORE     = "dseq_from_true"


def main():
    # ── Load features ────────────────────────────────────────────────────────
    print("Loading features...")
    df_raw   = read_features(str(FEATURES_CSV))
    data_cfg = DataConfig(features_file=str(FEATURES_CSV),
                          true_score_name=TRUE_SCORE,
                          test_size=0.0, predict_mode=True)
    df       = DatasetPreprocessor(data_cfg).preprocess(df_raw)
    scaler   = _load_scaler(str(SCALER_PATH), "rank")
    X_full   = scaler.transform(df).astype("float32")
    feat_names = list(scaler.feature_names)
    y_true   = df[TRUE_SCORE].values.astype("float32")
    n_feat   = len(feat_names)
    print(f"  {n_feat} features | {X_full.shape[0]} samples")

    # ── Pick cluster representatives ─────────────────────────────────────────
    print("Selecting cluster representatives...")
    clusters = pd.read_csv(CLUSTER_CSV)
    # best per cluster = highest z_combined
    reps = (clusters.sort_values("z_combined", ascending=False)
                    .groupby("cluster")
                    .first()
                    .reset_index()[["cluster", "feature_name", "z_combined"]])
    reps = reps.sort_values("z_combined", ascending=False).reset_index(drop=True)

    rep_names = reps["feature_name"].tolist()
    rep_idx   = [feat_names.index(f) for f in rep_names if f in feat_names]
    n_reps    = len(rep_idx)
    print(f"  {n_reps} representatives selected")
    print(f"  Representatives (by z_combined):")
    for _, row in reps.iterrows():
        print(f"    [{row['cluster']:>2}] z={row['z_combined']:>6.3f}  {row['feature_name']}")

    # ── Load model ───────────────────────────────────────────────────────────
    print("\nLoading model...")
    model = _load_model(str(MODEL_PATH))

    # ── (a) Baseline: all 153 features ───────────────────────────────────────
    y_base = model.predict(X_full, verbose=0).flatten()
    r_base, _ = pearsonr(y_true, y_base)
    sr_base, _ = spearmanr(y_true, y_base)
    mae_base   = np.abs(y_true - y_base).mean()
    print(f"\nBaseline (153 features):")
    print(f"  Pearson r  = {r_base:.4f}")
    print(f"  Spearman r = {sr_base:.4f}")
    print(f"  MAE        = {mae_base:.4f}")

    # ── (b) Reduced: only 31 representatives ─────────────────────────────────
    X_red = np.zeros_like(X_full)
    X_red[:, rep_idx] = X_full[:, rep_idx]

    y_red = model.predict(X_red, verbose=0).flatten()
    r_red, _ = pearsonr(y_true, y_red)
    sr_red, _ = spearmanr(y_true, y_red)
    mae_red   = np.abs(y_true - y_red).mean()
    print(f"\nReduced ({n_reps} cluster representatives):")
    print(f"  Pearson r  = {r_red:.4f}  (drop: {r_base - r_red:+.4f})")
    print(f"  Spearman r = {sr_red:.4f}  (drop: {sr_base - sr_red:+.4f})")
    print(f"  MAE        = {mae_red:.4f}  (change: {mae_red - mae_base:+.4f})")

    # ── Sweep: vary number of top clusters included ───────────────────────────
    print(f"\nSweep: r vs number of top clusters used...")
    sweep = []
    for k in range(1, n_reps + 1):
        idx_k = rep_idx[:k]
        X_k   = np.zeros_like(X_full)
        X_k[:, idx_k] = X_full[:, idx_k]
        y_k   = model.predict(X_k, verbose=0).flatten()
        r_k, _ = pearsonr(y_true, y_k)
        sweep.append({"k": k, "r": r_k,
                      "feature": reps.iloc[k-1]["feature_name"],
                      "z": reps.iloc[k-1]["z_combined"]})
        if k <= 10 or k % 5 == 0:
            print(f"  k={k:>3}: r={r_k:.4f}  (+{reps.iloc[k-1]['feature_name']})")

    sweep_df = pd.DataFrame(sweep)

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # left: sweep
    ax1.plot(sweep_df["k"], sweep_df["r"], color="#2980b9", linewidth=2, marker="o",
             markersize=4, label="Reduced model (top-k clusters)")
    ax1.axhline(r_base, color="#e74c3c", linewidth=1.5, linestyle="--",
                label=f"Baseline (all 153)  r={r_base:.4f}")
    ax1.axhline(r_red, color="#27ae60", linewidth=1.2, linestyle=":",
                label=f"All {n_reps} reps  r={r_red:.4f}")
    ax1.axvspan(0, n_reps, alpha=0.04, color="#2980b9")

    # annotate elbow region
    diffs = sweep_df["r"].diff().fillna(0)
    elbow = sweep_df.loc[diffs[diffs.cumsum() > 0.9 * sweep_df["r"].max()].index[:1]]

    ax1.set_xlabel("Number of cluster representatives used", fontsize=11)
    ax1.set_ylabel("Pearson r", fontsize=11)
    ax1.set_title("Model performance vs feature count\n(one representative per cluster)", fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.25)
    ax1.set_xlim(0, n_reps + 1)

    # right: scatter baseline vs reduced
    ax2.scatter(y_base, y_red, alpha=0.3, s=15, color="#8e44ad")
    mn, mx = min(y_base.min(), y_red.min()), max(y_base.max(), y_red.max())
    ax2.plot([mn, mx], [mn, mx], "k--", linewidth=1, alpha=0.5)
    ax2.set_xlabel(f"Baseline predictions (153 features,  r={r_base:.4f})", fontsize=10)
    ax2.set_ylabel(f"Reduced predictions ({n_reps} features,  r={r_red:.4f})", fontsize=10)
    ax2.set_title("Baseline vs Reduced predictions\n(each dot = one MSA)", fontsize=12)
    ax2.grid(alpha=0.2)

    plt.suptitle(
        f"Feature reduction: 153 → {n_reps} cluster representatives\n"
        f"Pearson r drop: {r_base:.4f} → {r_red:.4f}  (Δ={r_base-r_red:+.4f})",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    out = OUT_DIR / "reduced_model_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: reduced_model_comparison.png")
    print(f"\nConclusion: {n_feat} features → {n_reps} representatives, "
          f"Pearson r drop = {r_base - r_red:.4f} "
          f"({'negligible' if r_base - r_red < 0.01 else 'moderate' if r_base - r_red < 0.03 else 'significant'})")


if __name__ == "__main__":
    main()
