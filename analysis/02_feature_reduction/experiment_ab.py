"""
Experiment A (Conservative) and Experiment B (Aggressive) feature reduction.

Experiment A: 22 consensus_important + 1 rep per cluster from 105 unclear (|r|>0.8)
Experiment B: 22 consensus_important only

Both use weight zeroing (same mechanism as ablation) — no retraining.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import pearsonr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler, _load_model

FEATURES_CSV  = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
MODEL_PATH    = PROJECT_ROOT / "dl_model/input/orthomam_model2/regressor_model_0_mode1_dseq_from_true.keras"
SCALER_PATH   = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
UNIFIED_CSV   = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "unified_scores.csv"
OUT_DIR       = PROJECT_ROOT / "results_analyzer" / "ablation_output"
TRUE_SCORE    = "dseq_from_true"
CLUSTER_CORR_THRESH = 0.80   # |r| > 0.8 → same cluster for unclear features


def main():
    # ── Load unified scores ───────────────────────────────────────────────────
    uni = pd.read_csv(UNIFIED_CSV)
    consensus_important = uni[uni["agreement"] == "consensus_important"]["feature_name"].tolist()
    consensus_noisy     = uni[uni["agreement"] == "consensus_noisy"]["feature_name"].tolist()
    unclear             = uni[uni["agreement"].isin(["split","contradiction"])]["feature_name"].tolist()
    print(f"Groups: {len(consensus_important)} important | {len(consensus_noisy)} noisy | {len(unclear)} unclear")

    # ── Load & scale features ─────────────────────────────────────────────────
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
    feat_idx = {f: i for i, f in enumerate(feat_names)}
    print(f"  {len(feat_names)} features | {len(y_true)} samples")

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading model...")
    model = _load_model(str(MODEL_PATH))

    # ── Baseline ──────────────────────────────────────────────────────────────
    y_base = model.predict(X_full, verbose=0).flatten()
    r_base, _ = pearsonr(y_true, y_base)
    print(f"Baseline Pearson r = {r_base:.4f}")

    # ── Cluster unclear features at |r| > 0.8 ────────────────────────────────
    print(f"\nClustering {len(unclear)} unclear features at |r| > {CLUSTER_CORR_THRESH}...")
    unclear_present = [f for f in unclear if f in feat_idx]
    unclear_idx     = [feat_idx[f] for f in unclear_present]
    feat_df         = pd.DataFrame(X_full[:, unclear_idx], columns=unclear_present)
    corr_unclear    = feat_df.corr(method="pearson")

    dist = 1 - corr_unclear.abs().values
    dist = np.nan_to_num(dist, nan=1.0)
    np.clip(dist, 0, 1, out=dist)
    np.fill_diagonal(dist, 0.0)

    Z      = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z, t=1 - CLUSTER_CORR_THRESH, criterion="distance")
    n_clusters = labels.max()
    print(f"  Found {n_clusters} clusters among unclear features")

    # pick representative = highest unified_score per cluster
    uni_map = dict(zip(uni["feature_name"], uni["unified_score"]))
    unclear_cluster_df = pd.DataFrame({"feature_name": unclear_present, "cluster": labels})
    unclear_cluster_df["unified_score"] = unclear_cluster_df["feature_name"].map(uni_map)
    unclear_reps = (unclear_cluster_df
                    .sort_values("unified_score", ascending=False)
                    .groupby("cluster")
                    .first()
                    .reset_index()["feature_name"]
                    .tolist())
    print(f"  Representatives selected: {len(unclear_reps)}")

    # ── Define feature sets ───────────────────────────────────────────────────
    keep_A = sorted(set(consensus_important + unclear_reps), key=feat_names.index)
    keep_B = sorted(set(consensus_important), key=feat_names.index)
    print(f"\nExperiment A: {len(keep_A)} features")
    print(f"Experiment B: {len(keep_B)} features")

    def run_experiment(keep_list, name):
        keep_set = set(keep_list)
        zero_idx = [i for i, f in enumerate(feat_names) if f not in keep_set]
        X_exp    = X_full.copy()
        X_exp[:, zero_idx] = 0.0
        y_pred   = model.predict(X_exp, verbose=0).flatten()
        r, _     = pearsonr(y_true, y_pred)
        print(f"{name}: Pearson r = {r:.4f}  (drop = {r_base - r:+.4f}  from baseline {r_base:.4f})")
        return y_pred, r

    y_A, r_A = run_experiment(keep_A, "Experiment A")
    y_B, r_B = run_experiment(keep_B, "Experiment B")

    # ── Feature recommendation CSV ────────────────────────────────────────────
    rows = []
    for f in feat_names:
        grp = uni.loc[uni["feature_name"] == f, "agreement"].values
        grp = grp[0] if len(grp) else "unknown"

        if grp == "consensus_important":
            reason = "All 3 methods agree: important"
        elif grp == "consensus_noisy":
            reason = "All 3 methods agree: noisy/harmful"
        elif f in unclear_reps:
            reason = "Unclear cluster representative (best unified score in cluster)"
        elif f in set(unclear):
            c = unclear_cluster_df.loc[unclear_cluster_df["feature_name"]==f, "cluster"].values
            rep = unclear_reps[c[0]-1] if len(c) else "?"
            reason = f"Unclear — redundant with cluster representative"
        else:
            reason = grp

        rows.append({
            "feature_name": f,
            "group":        grp,
            "keep_A":       f in set(keep_A),
            "keep_B":       f in set(keep_B),
            "unified_score": uni_map.get(f, float("nan")),
            "reason":        reason,
        })

    rec = pd.DataFrame(rows).sort_values("unified_score", ascending=False).reset_index(drop=True)
    rec.to_csv(OUT_DIR / "feature_recommendation.csv", index=False)
    print(f"\nSaved: feature_recommendation.csv")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    def scatter(ax, y_pred, r_val, title, color):
        ax.scatter(y_true, y_pred, alpha=0.25, s=12, color=color)
        mn, mx = y_true.min(), y_true.max()
        ax.plot([mn, mx], [mn, mx], "k--", linewidth=1, alpha=0.4)
        ax.set_xlabel("True score", fontsize=11)
        ax.set_ylabel("Predicted score", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.text(0.05, 0.93, f"r = {r_val:.4f}", transform=ax.transAxes,
                fontsize=13, fontweight="bold", color=color)
        ax.grid(alpha=0.2)

    scatter(axes[0], y_base, r_base,
            f"Baseline\n(153 features)", "#2c3e50")
    scatter(axes[1], y_A, r_A,
            f"Experiment A — Conservative\n({len(keep_A)} features: 22 important + {len(unclear_reps)} cluster reps)",
            "#27ae60")
    scatter(axes[2], y_B, r_B,
            f"Experiment B — Aggressive\n({len(keep_B)} features: 22 important only)",
            "#e67e22")

    info_in_unclear = r_A - r_B
    plt.suptitle(
        f"Feature reduction experiments\n"
        f"Baseline: r={r_base:.4f}  →  A: r={r_A:.4f} (Δ={r_base-r_A:+.4f})  →  B: r={r_B:.4f} (Δ={r_base-r_B:+.4f})\n"
        f"Information in unclear features (A−B): Δr = {info_in_unclear:+.4f}",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "experiment_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: experiment_results.png")

    # ── Bar chart summary ─────────────────────────────────────────────────────
    fig2, ax = plt.subplots(figsize=(9, 5))
    labels_bar = [f"Baseline\n(153 features)", f"Exp A — Conservative\n({len(keep_A)} features)", f"Exp B — Aggressive\n({len(keep_B)} features)"]
    values = [r_base, r_A, r_B]
    colors = ["#2c3e50", "#27ae60", "#e67e22"]
    bars   = ax.bar(labels_bar, values, color=colors, alpha=0.85, width=0.5)
    ax.set_ylim(max(0, min(values) - 0.15), 1.0)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
                f"r = {val:.4f}", ha="center", fontsize=12, fontweight="bold")
    ax.set_ylabel("Pearson r", fontsize=12)
    ax.set_title("Feature reduction: performance vs feature count", fontsize=13)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(r_base, color="#2c3e50", linewidth=1, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "experiment_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: experiment_bar.png")

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"Baseline:     r = {r_base:.4f}  (153 features)")
    print(f"Experiment A: r = {r_A:.4f}  (drop of {r_base-r_A:+.4f} from baseline)  [{len(keep_A)} features]")
    print(f"Experiment B: r = {r_B:.4f}  (drop of {r_base-r_B:+.4f} from baseline)  [{len(keep_B)} features]")
    print(f"Information in unclear features (A−B): Δr = {info_in_unclear:+.4f}")
    print(f"{'='*55}")
    verdict = "negligible" if abs(r_base-r_A) < 0.01 else "moderate" if abs(r_base-r_A) < 0.05 else "significant"
    print(f"Verdict — Experiment A drop is {verdict}.")


if __name__ == "__main__":
    main()
