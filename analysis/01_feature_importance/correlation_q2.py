"""
Correlation analysis focused on Q2 contradiction features.
Q2 = SHAP ranks high, Ablation ranks neutral/negative.

Hypothesis: a Q2 feature is highly correlated with a truly important feature,
so SHAP gives it credit (shared game-theory value), while Ablation sees no
marginal drop because the important partner is still present and compensates.

Outputs:
  ablation_output/correlation_q2_heatmap.png  — heatmap Q2 features vs top partners
  ablation_output/correlated_pairs.csv        — all pairs |r| > 0.7, sorted
  ablation_output/q2_multicollinearity_bar.png
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig
from dl_model.pipeline.pretrained_predictor import _load_scaler

FEATURES_CSV = PROJECT_ROOT / "example_data" / "features" / "features_23410.csv"
SCALER_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
UNIFIED_CSV  = PROJECT_ROOT / "results_analyzer" / "ablation_output" / "unified_scores.csv"
OUT_DIR      = PROJECT_ROOT / "results_analyzer" / "ablation_output"
TRUE_SCORE   = "dseq_from_true"

STRONG_THRESHOLD = 0.80
REPORT_THRESHOLD = 0.70
TOP_N            = 5

Q2_FEATURES = [
    "gaps_1seq_len4plus",
    "sp_match_BLOSUM62",
    "av_gap_segment_length",
    "entropy_sum",
    "parsimony_sum",
    "constant_sites_pct",
]


def main():
    # ── Load scaled features ──────────────────────────────────────────────────
    print("Loading features...")
    df_raw   = read_features(str(FEATURES_CSV))
    data_cfg = DataConfig(features_file=str(FEATURES_CSV),
                          true_score_name=TRUE_SCORE,
                          test_size=0.0, predict_mode=True)
    df       = DatasetPreprocessor(data_cfg).preprocess(df_raw)
    scaler   = _load_scaler(str(SCALER_PATH), "rank")
    X        = scaler.transform(df).astype("float32")
    feat_names = list(scaler.feature_names)
    print(f"  {len(feat_names)} features | {X.shape[0]} samples")

    # ── Load group labels + SHAP/ablation scores ──────────────────────────────
    uni       = pd.read_csv(UNIFIED_CSV)
    grp_map   = dict(zip(uni["feature_name"], uni["agreement"]))
    score_map = dict(zip(uni["feature_name"], uni["unified_score"]))

    shap_df  = pd.read_csv(PROJECT_ROOT / "example_data" / "predictions" / "shap_23410.csv")
    abl_df   = pd.read_csv(OUT_DIR / "ablation_summary.csv")
    shap_df["feature_name"] = shap_df["feature"].str.replace("_rank$", "", regex=True)
    shap_rank  = dict(zip(shap_df["feature_name"], shap_df["rank"]))
    shap_val   = dict(zip(shap_df["feature_name"], shap_df["mean_shap"]))
    abl_delta  = dict(zip(abl_df["feature_name"], abl_df["delta"]))

    # ── Check Q2 features are present ────────────────────────────────────────
    missing    = [f for f in Q2_FEATURES if f not in feat_names]
    if missing:
        print(f"WARNING — not in scaler: {missing}")
    q2_present = [f for f in Q2_FEATURES if f in feat_names]

    # ── 153×153 Pearson correlation matrix ───────────────────────────────────
    print("Computing 153×153 Pearson correlation matrix...")
    feat_df = pd.DataFrame(X, columns=feat_names)
    corr    = feat_df.corr(method="pearson")
    print("  Done.")

    # ── Per-Q2-feature analysis ───────────────────────────────────────────────
    GROUP_LABEL = {
        "consensus_important": "consensus_important",
        "consensus_noisy":     "consensus_noisy",
        "split":               "split (unclear)",
        "contradiction":       "contradiction (unclear)",
        "unknown":             "unknown",
    }
    GROUP_COLOR = {
        "consensus_important": "#1a7a4a",
        "consensus_noisy":     "#b03030",
        "split":               "#a07800",
        "contradiction":       "#6a3d9a",
        "unknown":             "#555555",
    }

    print(f"\n{'═'*72}")
    print("Q2 CONTRADICTION FEATURES — top correlated partners")
    print(f"{'═'*72}")

    heatmap_cols = []   # all unique partners to include in heatmap

    for q2 in q2_present:
        q2_corrs    = corr[q2].drop(labels=[q2])
        abs_corrs   = q2_corrs.abs().sort_values(ascending=False)
        top         = abs_corrs.head(TOP_N)
        grp_q2      = grp_map.get(q2, "unknown")
        shap_r_q2   = shap_rank.get(q2, "?")
        shap_v_q2   = shap_val.get(q2, float("nan"))
        abl_d_q2    = abl_delta.get(q2, float("nan"))

        print(f"\n┌─ {q2}")
        print(f"│  Group: {grp_q2}  |  SHAP rank: {shap_r_q2}/153  |  SHAP value: {shap_v_q2:+.5f}  |  Ablation Δr: {abl_d_q2:+.5f}")
        print(f"│")
        print(f"│  {'#':<4} {'Partner feature':<48} {'|r|':>6}  {'sign':>5}  {'Group'}")
        print(f"│  {'─'*4} {'─'*48} {'─'*6}  {'─'*5}  {'─'*25}")

        for rank_i, (partner, abs_r) in enumerate(top.items(), 1):
            r_val   = corr.loc[q2, partner]
            sign    = "+" if r_val > 0 else "−"
            grp_p   = GROUP_LABEL.get(grp_map.get(partner, "unknown"), "unknown")
            strong  = "  ★ |r|>0.8" if abs_r >= STRONG_THRESHOLD else ""
            print(f"│  {rank_i:<4} {partner:<48} {abs_r:>6.3f}    {sign}     {grp_p}{strong}")
            heatmap_cols.append(partner)

        # Interpretation
        top1_name = top.index[0]
        top1_r    = top.iloc[0]
        top1_grp  = grp_map.get(top1_name, "unknown")

        print(f"│")
        print(f"│  Interpretation:")
        if top1_r >= STRONG_THRESHOLD and top1_grp == "consensus_important":
            print(f"│  ✓ CONTRADICTION EXPLAINED: strongly coupled with a consensus_important")
            print(f"│    feature [{top1_name}] (|r|={top1_r:.3f}).")
            print(f"│    SHAP distributes shared credit → inflates {q2}'s score.")
            print(f"│    Ablation: removing {q2} doesn't hurt because the partner compensates.")
        elif top1_r >= STRONG_THRESHOLD and top1_grp == "consensus_noisy":
            print(f"│  ~ PARTIAL: strongly correlated with another noisy feature")
            print(f"│    [{top1_name}] (|r|={top1_r:.3f}). Both are in a noisy cluster.")
            print(f"│    SHAP inflates both within the cluster; neither is causally important.")
        elif top1_r >= 0.60:
            print(f"│  ~ MODERATE correlation with [{top1_name}] (|r|={top1_r:.3f}).")
            print(f"│    Partial multicollinearity may explain some SHAP inflation,")
            print(f"│    but another mechanism (family-specific signal?) may also contribute.")
        else:
            print(f"│  ✗ UNEXPLAINED: all partners have |r| < 0.60.")
            print(f"│    The SHAP↑/Ablation↓ contradiction cannot be attributed to")
            print(f"│    multicollinearity. This feature may capture context-specific")
            print(f"│    signal not visible in single-feature ablation.")
        print(f"└{'─'*71}")

    # ── Collect all pairs |r| > 0.70 ─────────────────────────────────────────
    print(f"\nCollecting all pairs |r| > {REPORT_THRESHOLD}...")
    pairs = []
    for i in range(len(feat_names)):
        for j in range(i + 1, len(feat_names)):
            r = corr.iloc[i, j]
            if abs(r) >= REPORT_THRESHOLD:
                pairs.append({
                    "feature_a":   feat_names[i],
                    "feature_b":   feat_names[j],
                    "pearson_r":   round(r, 5),
                    "abs_r":       round(abs(r), 5),
                    "strong":      abs(r) >= STRONG_THRESHOLD,
                    "group_a":     grp_map.get(feat_names[i], "unknown"),
                    "group_b":     grp_map.get(feat_names[j], "unknown"),
                    "q2_involved": feat_names[i] in Q2_FEATURES or feat_names[j] in Q2_FEATURES,
                })

    pairs_df = (pd.DataFrame(pairs)
                .sort_values("abs_r", ascending=False)
                .reset_index(drop=True))
    pairs_df.to_csv(OUT_DIR / "correlated_pairs.csv", index=False)
    n_strong = (pairs_df["abs_r"] >= STRONG_THRESHOLD).sum()
    print(f"  Total pairs |r| > {REPORT_THRESHOLD}: {len(pairs_df)}")
    print(f"  Strong pairs |r| > {STRONG_THRESHOLD}: {n_strong}  ← MULTICOLLINEARITY FLAG")
    print(f"  Q2-involved  pairs: {pairs_df['q2_involved'].sum()}")
    print(f"  Saved: correlated_pairs.csv")

    # ── Heatmap: Q2 × unique top partners ────────────────────────────────────
    unique_cols = list(dict.fromkeys(heatmap_cols))   # deduplicated, insertion order
    heat_df     = corr.loc[q2_present, unique_cols]

    fig_w = max(12, len(unique_cols) * 0.6 + 3)
    fig_h = max(5,  len(q2_present)  * 1.1 + 3)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        heat_df, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, ax=ax,
        linewidths=0.5, linecolor="white",
        annot_kws={"size": 9},
        cbar_kws={"shrink": 0.65, "label": "Pearson r"},
    )

    # Colour x-axis labels by group
    for lbl in ax.get_xticklabels():
        fname = lbl.get_text()
        lbl.set_color(GROUP_COLOR.get(grp_map.get(fname, "unknown"), "#555555"))
        lbl.set_fontsize(8.5)
        lbl.set_fontweight("bold" if fname in Q2_FEATURES else "normal")

    for lbl in ax.get_yticklabels():
        lbl.set_color("#8B0000")
        lbl.set_fontsize(10)
        lbl.set_fontweight("bold")

    ax.set_title(
        "Q2 contradiction features × top-5 correlated partners\n"
        "Row = Q2 feature (SHAP↑ / Ablation↓)   "
        "Column color:  green = consensus_important  |  red = consensus_noisy  |  gold = split  |  purple = contradiction",
        fontsize=10, pad=16,
    )
    ax.set_xlabel("Partner features (colored by importance group)", fontsize=10)
    ax.set_ylabel("Q2 features", fontsize=10)
    plt.xticks(rotation=38, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "correlation_q2_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: correlation_q2_heatmap.png")

    # ── Bar: strong-partner count per Q2 feature ─────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(10, 4.5))
    counts_strong = []
    counts_mod    = []
    for q2 in q2_present:
        partners = corr[q2].drop(labels=[q2]).abs()
        counts_strong.append(int((partners >= STRONG_THRESHOLD).sum()))
        counts_mod.append(int(((partners >= REPORT_THRESHOLD) & (partners < STRONG_THRESHOLD)).sum()))

    x = np.arange(len(q2_present))
    ax2.bar(x, counts_strong,
            label=f"|r| ≥ {STRONG_THRESHOLD}  (strong multicollinearity)",
            color="#c0392b", alpha=0.85)
    ax2.bar(x, counts_mod, bottom=counts_strong,
            label=f"{REPORT_THRESHOLD} ≤ |r| < {STRONG_THRESHOLD}  (moderate)",
            color="#e67e22", alpha=0.75)

    for i, (s, m) in enumerate(zip(counts_strong, counts_mod)):
        ax2.text(i, s + m + 0.3, str(s + m), ha="center", fontsize=11, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(q2_present, fontsize=9, rotation=18, ha="right")
    ax2.set_ylabel("Number of correlated partners (out of 152)", fontsize=10)
    ax2.set_title(
        "Q2 features — multicollinearity load\n"
        "More correlated partners → stronger SHAP inflation → explains SHAP↑ / Ablation↓",
        fontsize=11,
    )
    ax2.legend(fontsize=9, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)
    for sp in ["top", "right"]: ax2.spines[sp].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "q2_multicollinearity_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: q2_multicollinearity_bar.png")

    # ── Final condensed summary ───────────────────────────────────────────────
    print(f"\n{'═'*72}")
    print("CONDENSED SUMMARY")
    print(f"{'═'*72}")
    print(f"{'Feature':<32} {'Strong':>7} {'Mod':>5}  {'Top partner':<32} {'|r|':>5}  {'Partner group'}")
    print(f"{'─'*32} {'─'*7} {'─'*5}  {'─'*32} {'─'*5}  {'─'*22}")
    for q2, ns, nm in zip(q2_present, counts_strong, counts_mod):
        top1_name = corr[q2].drop(labels=[q2]).abs().nlargest(1).index[0]
        top1_r    = corr[q2].drop(labels=[q2]).abs().nlargest(1).iloc[0]
        top1_grp  = grp_map.get(top1_name, "?")[:22]
        print(f"{q2:<32} {ns:>7} {nm:>5}  {top1_name:<32} {top1_r:>5.3f}  {top1_grp}")


if __name__ == "__main__":
    main()
