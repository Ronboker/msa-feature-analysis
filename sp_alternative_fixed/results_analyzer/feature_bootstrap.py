"""
Feature Bootstrap Importance Analysis.

Analogy to MSA bootstrap: instead of resampling alignment columns,
we resample feature subsets. For each of N_ITER iterations:
  - randomly select SUBSET_PCT of features
  - zero out the rest in the scaled input
  - run inference, measure Pearson r

Per feature we track:
  mean_r_in  = average r when this feature IS in the subset
  mean_r_out = average r when this feature is NOT in the subset
  importance = mean_r_in - mean_r_out
  std        = sqrt(var_in/n_in + var_out/n_out)  (SE of difference)

High importance + low std  → reliable, independently important
High importance + high std → important but context-dependent (interactions)
Low importance  + low std  → genuinely not needed
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import pearsonr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler, _load_model

FEATURES_CSV = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
MODEL_PATH   = PROJECT_ROOT / "dl_model/input/orthomam_model2/regressor_model_0_mode1_dseq_from_true.keras"
SCALER_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
OUT_DIR      = PROJECT_ROOT / "results_analyzer" / "ablation_output"
TRUE_SCORE   = "dseq_from_true"

N_ITER      = 200
SUBSET_PCT  = 0.50
SEED        = 42

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ── Load & preprocess ────────────────────────────────────────────────────
    print("Loading features...")
    df = read_features(str(FEATURES_CSV))
    data_cfg = DataConfig(
        features_file=str(FEATURES_CSV),
        true_score_name=TRUE_SCORE,
        test_size=0.0,
        predict_mode=True,
    )
    df = DatasetPreprocessor(data_cfg).preprocess(df)

    print("Loading scaler...")
    scaler   = _load_scaler(str(SCALER_PATH), "rank")
    X_scaled = scaler.transform(df).astype("float32")
    feature_names = list(scaler.feature_names)
    n_features = len(feature_names)
    subset_size = max(1, int(n_features * SUBSET_PCT))

    y_true = df[TRUE_SCORE].values.astype("float32")
    print(f"Features: {n_features}  |  Rows: {X_scaled.shape[0]}  |  Subset size: {subset_size}")

    print("Loading model...")
    model = _load_model(str(MODEL_PATH))

    # baseline
    y_base = model.predict(X_scaled, verbose=0).flatten()
    baseline_r, _ = pearsonr(y_true, y_base)
    print(f"Baseline Pearson r = {baseline_r:.4f}")

    # ── Bootstrap iterations ─────────────────────────────────────────────────
    r_when_in  = [[] for _ in range(n_features)]
    r_when_out = [[] for _ in range(n_features)]

    print(f"\nRunning {N_ITER} bootstrap iterations ({SUBSET_PCT*100:.0f}% features each)...")
    for it in range(N_ITER):
        if (it + 1) % 20 == 0:
            print(f"  iter {it+1}/{N_ITER}")

        selected = rng.choice(n_features, size=subset_size, replace=False)
        sel_set  = set(selected.tolist())

        X_sub = X_scaled.copy()
        non_sel = [j for j in range(n_features) if j not in sel_set]
        X_sub[:, non_sel] = 0.0

        y_pred = model.predict(X_sub, verbose=0).flatten()
        r, _   = pearsonr(y_true, y_pred)

        for j in range(n_features):
            if j in sel_set:
                r_when_in[j].append(r)
            else:
                r_when_out[j].append(r)

    # ── Compute statistics ───────────────────────────────────────────────────
    rows = []
    for j, feat in enumerate(feature_names):
        inn  = np.array(r_when_in[j])
        out  = np.array(r_when_out[j])
        imp  = inn.mean() - out.mean()
        se   = np.sqrt(inn.var() / len(inn) + out.var() / len(out))
        rows.append({
            "feature_name": feat,
            "importance":   imp,
            "se":           se,
            "ci95_lo":      imp - 1.96 * se,
            "ci95_hi":      imp + 1.96 * se,
            "mean_r_in":    inn.mean(),
            "mean_r_out":   out.mean(),
            "std_in":       inn.std(),
            "std_out":      out.std(),
            "reliable":     abs(imp) / (se + 1e-9),   # SNR: how many SEs away from 0
        })

    res = pd.DataFrame(rows).sort_values("importance", ascending=True).reset_index(drop=True)
    res.to_csv(OUT_DIR / "bootstrap_importance.csv", index=False)
    print(f"\nSaved: bootstrap_importance.csv")

    # ── Load Z-score data for cross-method comparison ────────────────────────
    try:
        zdf = pd.read_csv(OUT_DIR / "impact_zscore.csv")
        res = res.merge(zdf[["feature_name", "z_ablation", "z_shap", "z_combined",
                              "quadrant"]], on="feature_name", how="left")
    except Exception:
        res["quadrant"] = "unknown"

    # ── Plot 1: all features sorted by bootstrap importance ──────────────────
    n = len(res)
    y = np.arange(n)
    fig, ax = plt.subplots(figsize=(13, n * 0.28 + 3))

    colors = ["#27ae60" if v >= 0 else "#e74c3c" for v in res["importance"]]
    ax.barh(y, res["importance"], color=colors, alpha=0.8, height=0.6)
    ax.errorbar(res["importance"], y,
                xerr=1.96 * res["se"],
                fmt="none", color="black", linewidth=0.6, capsize=2, alpha=0.6)

    ax.axvline(0, color="black", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(res["feature_name"], fontsize=5.5)
    ax.set_xlabel("Bootstrap importance  (mean_r_in − mean_r_out)  ±95% CI", fontsize=11)
    ax.set_title(
        f"Feature Bootstrap Importance — {N_ITER} iterations, {SUBSET_PCT*100:.0f}% features per subset\n"
        f"Error bars = 95% CI   |   Baseline r = {baseline_r:.4f}",
        fontsize=12,
    )
    ax.grid(axis="x", alpha=0.2)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "bootstrap_all.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: bootstrap_all.png")

    # ── Plot 2: top 30 + quadrant coloring ───────────────────────────────────
    top15   = res.tail(15).copy()
    noisy15 = res.head(15).copy()
    df30 = pd.concat([noisy15, top15]).reset_index(drop=True)
    y30  = np.arange(len(df30))

    Q_COLORS = {
        "Q1: Both agree — Important":              "#27ae60",
        "Q2: SHAP↑ Ablation↓ — Redundant?":       "#8e44ad",
        "Q3: Both agree — Noisy":                  "#e74c3c",
        "Q4: Ablation↑ SHAP↓ — Hidden importance?":"#e67e22",
        "unknown": "#999999",
    }
    bar_colors30 = [Q_COLORS.get(q, "#999999") for q in df30["quadrant"]]

    fig2, ax2 = plt.subplots(figsize=(13, len(df30) * 0.55 + 3))
    ax2.barh(y30, df30["importance"], color=bar_colors30, alpha=0.85, height=0.6)
    ax2.errorbar(df30["importance"], y30,
                 xerr=1.96 * df30["se"],
                 fmt="none", color="black", linewidth=0.8, capsize=3, alpha=0.7)

    ax2.axvline(0, color="black", linewidth=0.9)
    ax2.axhline(14.5, color="gray", linewidth=1.2, linestyle="--", alpha=0.5)
    ax2.set_yticks(y30)
    ax2.set_yticklabels(df30["feature_name"], fontsize=9)
    ax2.set_xlabel("Bootstrap importance  (mean_r_in − mean_r_out)  ±95% CI", fontsize=11)
    ax2.set_title(
        f"Top 15 impactful + Top 15 noisy — Bootstrap importance\n"
        f"Color = quadrant from SHAP vs Ablation contradiction map",
        fontsize=12,
    )

    legend_handles = [mpatches.Patch(color=c, label=q) for q, c in Q_COLORS.items()
                      if q != "unknown"]
    ax2.legend(handles=legend_handles, loc="lower right", fontsize=8)
    ax2.grid(axis="x", alpha=0.2)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "bootstrap_top30.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: bootstrap_top30.png")

    # ── Plot 3: Reliability — importance vs SE (SNR scatter) ─────────────────
    fig3, ax3 = plt.subplots(figsize=(11, 9))
    for q, color in Q_COLORS.items():
        if q == "unknown": continue
        sub = res[res["quadrant"] == q]
        ax3.scatter(sub["importance"], sub["se"], c=color, s=50, alpha=0.75, label=q)

    # label most reliable features (high SNR, either positive or negative)
    top_reliable = res.nlargest(8, "reliable")
    bot_reliable = res[res["importance"] < 0].nlargest(5, "reliable")
    for _, row in pd.concat([top_reliable, bot_reliable]).iterrows():
        ax3.annotate(row["feature_name"],
                     (row["importance"], row["se"]),
                     fontsize=6.5, xytext=(4, 3), textcoords="offset points")

    ax3.axvline(0, color="black", linewidth=0.8, alpha=0.5)
    ax3.set_xlabel("Bootstrap importance  (positive = important)", fontsize=12)
    ax3.set_ylabel("Standard error  (lower = more reliable)", fontsize=12)
    ax3.set_title(
        "Reliability map: importance vs uncertainty\n"
        "Bottom-right = high importance, high confidence\n"
        "Top = context-dependent (important only with certain feature combinations)",
        fontsize=11,
    )
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(alpha=0.2)
    for spine in ["top", "right"]:
        ax3.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "bootstrap_reliability.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: bootstrap_reliability.png")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\nBaseline r = {baseline_r:.4f}")
    print(f"\nTop 10 most important (bootstrap):")
    print(res.tail(10)[["feature_name","importance","se","reliable","quadrant"]].iloc[::-1].to_string(index=False))
    print(f"\nTop 10 most noisy (bootstrap):")
    print(res.head(10)[["feature_name","importance","se","reliable","quadrant"]].to_string(index=False))
    print(f"\nQ2 features (SHAP↑ Ablation↓) bootstrap verdict:")
    q2 = res[res["quadrant"] == "Q2: SHAP↑ Ablation↓ — Redundant?"].sort_values("importance", ascending=False)
    print(q2[["feature_name","importance","se","reliable"]].head(10).to_string(index=False))
    print(f"\nQ4 features (Ablation↑ SHAP↓) bootstrap verdict:")
    q4 = res[res["quadrant"] == "Q4: Ablation↑ SHAP↓ — Hidden importance?"].sort_values("importance", ascending=False)
    print(q4[["feature_name","importance","se","reliable"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
