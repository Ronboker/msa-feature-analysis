"""
Bootstrap feature importance analysis.

For each iteration:
  - randomly sample 50% of features
  - zero out the rest in the scaled input (same mechanism as ablation)
  - run inference, measure Pearson r

Per feature:
  mean_importance = mean(r | in subset) - mean(r | not in subset)
  std_importance  = SE of the difference
  ci95_lo/hi      = 95% confidence interval
  unstable        = std > 0.5 * |mean|   (high variance relative to signal)

Outputs:
  bootstrap_results.csv
  bootstrap_variance_plot.png
  bootstrap_vs_ablation_vs_shap.png
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import pearsonr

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
SHAP_CSV        = PROJECT_ROOT / "example_data" / "predictions" / "shap_23410.csv"
OUT_DIR         = PROJECT_ROOT / "results_analyzer" / "ablation_output"
TRUE_SCORE      = "dseq_from_true"

N_ITER     = 200
SUBSET_PCT = 0.50
SEED       = 42

CONTRADICTION_FEATURES = [
    "gaps_1seq_len4plus",
    "sp_go_norm",
    "k_mer_max_K20",
    "entropy_sum",
    "sp_match_BLOSUM62",
    "constant_sites_pct",
]


def load_features(csv_path: Path, data_cfg_kwargs: dict) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        df_raw = read_features(str(csv_path))
        if len(df_raw) < 2:
            return None
        cfg = DataConfig(**data_cfg_kwargs)
        df  = DatasetPreprocessor(cfg).preprocess(df_raw)
        if TRUE_SCORE not in df.columns:
            return None
        return df, df_raw
    except Exception as e:
        print(f"  Could not load {csv_path.name}: {e}")
        return None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    base_cfg = dict(features_file=str(FEATURES_23410),
                    true_score_name=TRUE_SCORE,
                    test_size=0.0, predict_mode=True)

    # ── Load features (combine families if both available) ────────────────────
    print("Loading features...")
    scaler = _load_scaler(str(SCALER_PATH), "rank")
    feat_names = list(scaler.feature_names)
    n_feat = len(feat_names)

    dfs_scaled, dfs_y = [], []

    for csv_path in [FEATURES_23410, FEATURES_348262]:
        result = load_features(csv_path, {**base_cfg, "features_file": str(csv_path)})
        if result is None:
            print(f"  Skipping {csv_path.name} (empty or missing)")
            continue
        df, _ = result
        X = scaler.transform(df).astype("float32")
        y = df[TRUE_SCORE].values.astype("float32")
        dfs_scaled.append(X)
        dfs_y.append(y)
        print(f"  Loaded {csv_path.name}: {len(y)} samples")

    X_all = np.concatenate(dfs_scaled, axis=0)
    y_all = np.concatenate(dfs_y, axis=0)
    print(f"  Total: {len(y_all)} samples | {n_feat} features")

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading model...")
    model = _load_model(str(MODEL_PATH))

    y_base = model.predict(X_all, verbose=0).flatten()
    baseline_r, _ = pearsonr(y_all, y_base)
    print(f"Baseline Pearson r = {baseline_r:.4f}")

    subset_size = max(1, int(n_feat * SUBSET_PCT))

    # ── Bootstrap ─────────────────────────────────────────────────────────────
    print(f"\nRunning {N_ITER} iterations ({SUBSET_PCT*100:.0f}% features each)...")
    r_in  = [[] for _ in range(n_feat)]
    r_out = [[] for _ in range(n_feat)]

    for it in range(N_ITER):
        if (it + 1) % 50 == 0:
            print(f"  iter {it+1}/{N_ITER}")

        sel     = rng.choice(n_feat, size=subset_size, replace=False)
        sel_set = set(sel.tolist())
        non_sel = [j for j in range(n_feat) if j not in sel_set]

        X_sub = X_all.copy()
        X_sub[:, non_sel] = 0.0

        y_pred = model.predict(X_sub, verbose=0).flatten()
        r, _   = pearsonr(y_all, y_pred)

        for j in range(n_feat):
            (r_in[j] if j in sel_set else r_out[j]).append(r)

    # ── Compute statistics ────────────────────────────────────────────────────
    rows = []
    for j, feat in enumerate(feat_names):
        inn = np.array(r_in[j])
        out = np.array(r_out[j])
        imp = inn.mean() - out.mean()
        se  = np.sqrt(inn.var() / len(inn) + out.var() / len(out))
        rows.append({
            "feature_name": feat,
            "mean_importance": imp,
            "std_importance":  se,
            "ci95_lo":         imp - 1.96 * se,
            "ci95_hi":         imp + 1.96 * se,
            "mean_r_in":       inn.mean(),
            "mean_r_out":      out.mean(),
            "unstable":        se > 0.5 * abs(imp) if imp != 0 else False,
            "snr":             abs(imp) / (se + 1e-9),
            "contradiction":   feat in CONTRADICTION_FEATURES,
        })

    res = pd.DataFrame(rows).sort_values("mean_importance", ascending=True).reset_index(drop=True)
    res.to_csv(OUT_DIR / "bootstrap_results.csv", index=False)
    print(f"\nSaved: bootstrap_results.csv")
    print(f"Unstable features: {res['unstable'].sum()} / {len(res)}")

    # ── Print contradiction features ──────────────────────────────────────────
    print(f"\n── Contradiction feature verdicts ───────────────────────────────")
    contra = res[res["contradiction"]].sort_values("mean_importance", ascending=False)
    for _, row in contra.iterrows():
        stable = "STABLE  " if not row["unstable"] else "UNSTABLE"
        print(f"  {stable}  imp={row['mean_importance']:+.5f}  "
              f"CI=[{row['ci95_lo']:+.5f}, {row['ci95_hi']:+.5f}]  "
              f"{row['feature_name']}")

    # ── Plot 1: Variance plot — sorted by std ─────────────────────────────────
    res_by_std = res.sort_values("std_importance", ascending=True).reset_index(drop=True)
    n = len(res_by_std)
    y_pos = np.arange(n)

    fig, ax = plt.subplots(figsize=(12, n * 0.28 + 3))
    colors = []
    for _, row in res_by_std.iterrows():
        if row["contradiction"]:       colors.append("#e74c3c")
        elif row["unstable"]:          colors.append("#e67e22")
        else:                          colors.append("#2980b9")

    ax.barh(y_pos, res_by_std["std_importance"], color=colors, alpha=0.8, height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(res_by_std["feature_name"], fontsize=5.5)
    ax.set_xlabel("Std of importance  (higher = more context-dependent)", fontsize=11)
    ax.set_title(
        f"Bootstrap variance — sorted by std\n"
        f"{N_ITER} iterations  |  Baseline r = {baseline_r:.4f}",
        fontsize=12,
    )
    legend_handles = [
        mpatches.Patch(color="#2980b9", label="Stable"),
        mpatches.Patch(color="#e67e22", label="Unstable (std > 0.5×|mean|)"),
        mpatches.Patch(color="#e74c3c", label="Contradiction feature"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "bootstrap_variance_plot.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: bootstrap_variance_plot.png")

    # ── Plot 2: 3-way comparison (Bootstrap vs Ablation vs SHAP) ─────────────
    abl  = pd.read_csv(ABL_CSV)
    shap = pd.read_csv(SHAP_CSV)
    shap["feature_name"] = shap["feature"].str.replace("_rank$", "", regex=True)

    # Z-score each independently
    def zscore(s):
        return (s - s.mean()) / (s.std() + 1e-9)

    abl["z_abl"]  = zscore(-abl["delta"])
    shap["z_shap"] = zscore(shap["mean_shap"])
    res["z_boot"]  = zscore(res["mean_importance"])

    merged = (res[["feature_name","z_boot","mean_importance","std_importance","unstable","contradiction"]]
              .merge(abl[["feature_name","z_abl","delta"]], on="feature_name", how="inner")
              .merge(shap[["feature_name","z_shap","mean_abs_shap"]], on="feature_name", how="inner"))

    fig2, axes = plt.subplots(1, 3, figsize=(18, 7))

    def scatter_panel(ax, x_col, y_col, xlabel, ylabel, title):
        norm = merged[~merged["contradiction"]]
        contra = merged[merged["contradiction"]]
        ax.scatter(norm[x_col], norm[y_col], alpha=0.4, s=25, color="#95a5a6", label="Other features")
        ax.scatter(contra[x_col], contra[y_col], s=90, color="#e74c3c",
                   zorder=5, label="Contradiction features", edgecolors="black", linewidth=0.8)
        for _, row in contra.iterrows():
            ax.annotate(row["feature_name"], (row[x_col], row[y_col]),
                        fontsize=6.5, xytext=(5, 3), textcoords="offset points",
                        color="#c0392b")
        ax.axvline(0, color="black", linewidth=0.7, alpha=0.4)
        ax.axhline(0, color="black", linewidth=0.7, alpha=0.4)
        mn = min(merged[x_col].min(), merged[y_col].min()) - 0.3
        mx = max(merged[x_col].max(), merged[y_col].max()) + 0.3
        ax.plot([mn, mx], [mn, mx], "k--", linewidth=0.8, alpha=0.3, label="Perfect agreement")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    scatter_panel(axes[0], "z_abl",  "z_boot",
                  "Ablation Z-score", "Bootstrap Z-score",
                  "Ablation vs Bootstrap")
    scatter_panel(axes[1], "z_shap", "z_boot",
                  "SHAP Z-score", "Bootstrap Z-score",
                  "SHAP vs Bootstrap")
    scatter_panel(axes[2], "z_abl",  "z_shap",
                  "Ablation Z-score", "SHAP Z-score",
                  "Ablation vs SHAP")

    # Pearson r between methods
    r_ab, _ = pearsonr(merged["z_abl"],  merged["z_boot"])
    r_sb, _ = pearsonr(merged["z_shap"], merged["z_boot"])
    r_as, _ = pearsonr(merged["z_abl"],  merged["z_shap"])
    axes[0].set_title(f"Ablation vs Bootstrap  (r={r_ab:.2f})", fontsize=11)
    axes[1].set_title(f"SHAP vs Bootstrap  (r={r_sb:.2f})", fontsize=11)
    axes[2].set_title(f"Ablation vs SHAP  (r={r_as:.2f})", fontsize=11)

    plt.suptitle(
        "3-way comparison: Ablation / SHAP / Bootstrap — Z-score normalized\n"
        "Red = contradiction features highlighted",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "bootstrap_vs_ablation_vs_shap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: bootstrap_vs_ablation_vs_shap.png")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n── Method agreement (Pearson r between Z-scores) ────────────────")
    print(f"  Ablation  vs Bootstrap: r = {r_ab:.3f}")
    print(f"  SHAP      vs Bootstrap: r = {r_sb:.3f}")
    print(f"  Ablation  vs SHAP:      r = {r_as:.3f}")

    print(f"\n── Top 10 most important (bootstrap) ────────────────────────────")
    top = res.nlargest(10, "mean_importance")
    print(top[["feature_name","mean_importance","std_importance","unstable"]].to_string(index=False))

    print(f"\n── Top 10 most noisy (bootstrap) ────────────────────────────────")
    bot = res.nsmallest(10, "mean_importance")
    print(bot[["feature_name","mean_importance","std_importance","unstable"]].to_string(index=False))


if __name__ == "__main__":
    main()
