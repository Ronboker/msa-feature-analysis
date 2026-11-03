"""
Sequential Backward Feature Elimination (SBFE) with Retraining
==============================================================
Usage:
  python sequential_elimination.py --dataset balibase --model model2
  python sequential_elimination.py --dataset orthomam --model model2
  python sequential_elimination.py --dataset balibase --model model1
  python sequential_elimination.py --dataset orthomam --model model1

Each round:
  1. Train model from scratch with current feature set
  2. Measure per-family metric on held-out test families
  3. Check stopping criteria:
       - Hard floor  : metric < FLOOR (0.85)
       - Tolerance   : metric dropped > TOLERANCE from best
  4. Permutation importance on test set → find least important feature
  5. Drop it permanently, go to next round

MODEL1: loss=mse,         scaler=standard  → per-family Pearson r
MODEL2: loss=custom_mse,  scaler=rank      → per-family Spearman ρ
"""
from __future__ import annotations

import sys
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split as skl_train_test_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.config.config import FeatureConfig, TrainConfig, OutputConfig, DataConfig
from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.data_processing.scaling import FeatureScaler
from dl_model.modeling.model_train import Trainer

import warnings
warnings.filterwarnings("ignore", message=".*PyDataset.*super.*__init__.*")

logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("dl_model").setLevel(logging.ERROR)

# ── PATHS ─────────────────────────────────────────────────────────────────────
LAB_ROOT = Path(__file__).resolve().parents[2]

DATA_FILES = {
    "balibase": LAB_ROOT / "balibase_features_w_aligner_090426.csv",
    "orthomam": LAB_ROOT / "orthomam_features_w_aligner_090426.csv",
}

TARGET_COL  = "dseq_from_true"
GROUP_COL   = "code1"
ALIGNER_COL = "aligner"

# ── STOPPING ──────────────────────────────────────────────────────────────────
FLOOR     = 0.85
TOLERANCE = 0.01
SPLIT_SEED = 1234  # overridden by --seed CLI argument

# ── MODEL CONFIGS (architecture extracted from trained models in SoP_Results) ─

TRAIN_CFGS = {
    ("balibase", "model1"): TrainConfig(
        epochs=50, batch_size=64, learning_rate=0.00009,
        neurons=(64, 64, 512, 128), dropout_rate=0.1,
        regularizer_name="l1_l2", l1=2.77e-6, l2=1.03e-5,
        loss_fn="mse", batch_generation="standard",
    ),
    ("balibase", "model2"): TrainConfig(
        epochs=50, batch_size=64, learning_rate=0.0022,
        neurons=(190, 180, 256, 0), dropout_rate=0.32,
        regularizer_name="l1_l2", l1=2.83e-5, l2=4.16e-7,
        loss_fn="custom_mse", top_k=8, mse_weight=1.0, ranking_weight=0.28,
        batch_generation="custom",
    ),
    ("orthomam", "model1"): TrainConfig(
        epochs=50, batch_size=128, learning_rate=0.0001,
        neurons=(256, 16, 128, 64), dropout_rate=0.34,
        regularizer_name="l2", l2=6.77e-5,
        loss_fn="mse", batch_generation="standard",
    ),
    ("orthomam", "model2"): TrainConfig(
        epochs=50, batch_size=32, learning_rate=0.0022,
        neurons=(64, 128, 64, 512), dropout_rate=0.24,
        regularizer_name="l2", l2=1.65e-5,
        loss_fn="custom_mse", top_k=8, mse_weight=1.0, ranking_weight=1.33,
        batch_generation="custom",
    ),
}

FEAT_CFGS = {
    "model1": FeatureConfig(mode=1, remove_correlated_features=False,
                            scaler_type_features="standard", scaler_type_labels="standard"),
    "model2": FeatureConfig(mode=1, remove_correlated_features=False,
                            scaler_type_features="rank",     scaler_type_labels="rank"),
}

METRIC_KIND = {"model1": "pearsonr", "model2": "spearmanr"}

SILENT_OUT = OutputConfig(
    out_dir="/tmp/sbfe_tmp",
    verbose=False,
    save_model=False, save_scaled_csv=False, save_predictions_csv=False,
    save_plots=False, save_features_csv=False, save_scaler=False,
)


# ── DATA ──────────────────────────────────────────────────────────────────────

def load_split_data(dataset: str, seed: int = SPLIT_SEED, test_size: float = 0.20):
    data_file = DATA_FILES[dataset]
    print(f"  Reading {data_file.name} …")

    df_raw = read_features(str(data_file))
    cfg    = DataConfig(features_file=str(data_file),
                        true_score_name=TARGET_COL,
                        test_size=0.0, predict_mode=True)
    df = DatasetPreprocessor(cfg).preprocess(df_raw)
    df[GROUP_COL] = df[GROUP_COL].astype(str)

    unique_fam = np.unique(df[GROUP_COL].values)
    train_fam, test_fam_arr = skl_train_test_split(
        unique_fam, test_size=test_size, random_state=seed
    )
    test_fam = set(test_fam_arr)

    test_mask  = df[GROUP_COL].isin(test_fam).values
    train_mask = ~test_mask

    df_train = df[train_mask].reset_index(drop=True)
    df_test  = df[test_mask].reset_index(drop=True)

    drop = {TARGET_COL, GROUP_COL, ALIGNER_COL, "code", "ssp_from_true", "dpos_from_true"}
    feat_names = [c for c in df.columns
                  if c not in drop and pd.api.types.is_numeric_dtype(df[c])]

    print(f"  Train : {len(df_train):,} rows  ({df_train[GROUP_COL].nunique()} families)")
    print(f"  Test  : {len(df_test):,} rows  ({df_test[GROUP_COL].nunique()} families)")
    print(f"  Features : {len(feat_names)}")
    return df_train, df_test, feat_names


# ── METRIC ────────────────────────────────────────────────────────────────────

def per_family_metric(y_true: np.ndarray, y_hat: np.ndarray,
                      families: np.ndarray, kind: str) -> float:
    vals = []
    for fam in np.unique(families):
        mask = families == fam
        if mask.sum() < 3:
            continue
        yt, yh = y_true[mask], y_hat[mask]
        r = pearsonr(yt, yh)[0] if kind == "pearsonr" else spearmanr(yt, yh)[0]
        if not np.isnan(r):
            vals.append(r)
    return float(np.mean(vals)) if vals else float("nan")


# ── SCALE + TRAIN ─────────────────────────────────────────────────────────────

def scale_and_train(df_train, df_test, active_names, feat_cfg, train_cfg):
    X_train_df = df_train[active_names].fillna(0)
    X_test_df  = df_test[active_names].fillna(0)

    y_train = df_train[TARGET_COL]
    y_test  = df_test[TARGET_COL]
    groups_train = df_train[GROUP_COL]
    groups_test  = df_test[GROUP_COL]

    fs = FeatureScaler(feat_cfg)
    X_train_s, X_test_s = fs.fit_transform_X(df_train, df_test, X_train_df, X_test_df)
    y_train_s, y_test_s = fs.transform_y(y_train, y_test, groups_train, groups_test)

    trainer = Trainer(SILENT_OUT)
    results = trainer.fit_predict(
        X_train=X_train_s, y_train=y_train_s,
        X_test=X_test_s,   y_test=y_test_s,
        train_cfg=train_cfg,
        train_df=df_train,
        groups_train=groups_train,
        aligners_train=df_train[ALIGNER_COL],
    )
    return results["model"], X_test_s, y_test.values, groups_test.values


# ── PERMUTATION IMPORTANCE ────────────────────────────────────────────────────

def permutation_importance(model, X_test_s, y_test, families,
                           active_names, metric_kind, rng):
    baseline = per_family_metric(
        y_test, model.predict(X_test_s, verbose=0).flatten(), families, metric_kind
    )
    importances = {}
    for i, fname in enumerate(active_names):
        X_perm = X_test_s.copy()
        rng.shuffle(X_perm[:, i])
        score = per_family_metric(
            y_test, model.predict(X_perm, verbose=0).flatten(), families, metric_kind
        )
        importances[fname] = baseline - score
    return importances


# ── SBFE LOOP ─────────────────────────────────────────────────────────────────

def run_sbfe(dataset: str, model_key: str, split_seed: int = SPLIT_SEED, full_run: bool = False):
    feat_cfg    = FEAT_CFGS[model_key]
    train_cfg   = TRAIN_CFGS[(dataset, model_key)]
    metric_kind = METRIC_KIND[model_key]
    label       = f"{dataset.upper()}_{model_key.upper()}"

    tag = "full" if full_run else f"tol{TOLERANCE}"
    out_dir = (Path(__file__).parent / "ablation_output" / "sbfe_retrain"
               / tag / f"seed_{split_seed}" / label)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*62}")
    print(f"SBFE with Retraining  [{label}]")
    print(f"  Metric    : per-family {'Pearson r' if metric_kind=='pearsonr' else 'Spearman ρ'}")
    if full_run:
        print(f"  Mode      : FULL RUN  (no early stop, down to 1 feature)   Seed : {split_seed}")
    else:
        print(f"  Floor     : {FLOOR}   Tolerance : {TOLERANCE}   Seed : {split_seed}")
    print("=" * 62)

    print("\nLoading data …")
    df_train, df_test, feat_names = load_split_data(dataset, seed=split_seed)

    rng           = np.random.default_rng(42)
    active_names  = list(feat_names)
    history       = []
    best_metric   = -np.inf
    best_features = list(feat_names)
    best_round    = 0
    round_num     = 0

    pbar = tqdm(desc=label, unit="round")

    while len(active_names) > 1:
        pbar.set_postfix({"n_feat": len(active_names), "best": f"{best_metric:.4f}"})
        print(f"\n[Round {round_num}]  {len(active_names)} features …", flush=True)

        model, X_test_s, y_test, families = scale_and_train(
            df_train, df_test, active_names, feat_cfg, train_cfg
        )

        y_hat   = model.predict(X_test_s, verbose=0).flatten()
        current = per_family_metric(y_test, y_hat, families, metric_kind)
        print(f"       metric = {current:.4f}  (best = {best_metric:.4f})", flush=True)

        is_best = current > best_metric
        if is_best:
            best_metric   = current
            best_features = list(active_names)
            best_round    = round_num

        # Hard floor
        if not full_run and current < FLOOR:
            print(f"\n⛔  Hard floor: {current:.4f} < {FLOOR}  → STOP")
            history.append({"round": round_num, "n_features": len(active_names),
                            "metric": current, "feature_removed": None,
                            "is_best": is_best, "stop_reason": "floor"})
            pbar.update(1)
            break

        # Tolerance
        if not full_run and round_num > 0 and current < best_metric - TOLERANCE:
            print(f"\n⚠  Tolerance: {best_metric:.4f} → {current:.4f}  → STOP")
            history.append({"round": round_num, "n_features": len(active_names),
                            "metric": current, "feature_removed": None,
                            "is_best": False, "stop_reason": "tolerance"})
            pbar.update(1)
            break

        print(f"       Computing permutation importance …", flush=True)
        importances  = permutation_importance(
            model, X_test_s, y_test, families, active_names, metric_kind, rng
        )
        drop_feature = min(importances, key=importances.get)
        print(f"       Drop : '{drop_feature}'  (imp={importances[drop_feature]:+.5f})", flush=True)

        history.append({"round": round_num, "n_features": len(active_names),
                        "metric": current, "feature_removed": drop_feature,
                        "is_best": is_best, "stop_reason": ""})

        active_names.remove(drop_feature)
        round_num += 1
        pbar.update(1)

    pbar.close()

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "sbfe_history.csv", index=False)
    (out_dir / "sbfe_best_features.txt").write_text("\n".join(best_features))

    print(f"\n{'='*62}")
    print(f"SUMMARY  [{label}]")
    print(f"  Rounds        : {round_num}")
    print(f"  Best round    : {best_round}  →  {len(best_features)} features")
    print(f"  Best metric   : {best_metric:.4f}")
    print(f"  Optimal features ({len(best_features)}):")
    for f in best_features:
        print(f"    • {f}")
    print("=" * 62)

    _plot(hist_df, best_round, best_metric, label, metric_kind, out_dir)


def _plot(hist_df, best_round, best_metric, label, metric_kind, out_dir):
    valid = hist_df.dropna(subset=["metric"])
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(valid["n_features"], valid["metric"], color="#2980b9", linewidth=2.2,
            zorder=3, label=f"Per-family {'Pearson r' if metric_kind=='pearsonr' else 'Spearman ρ'}")
    ax.axhline(FLOOR, color="#e74c3c", linewidth=1.2, linestyle="--",
               label=f"Hard floor = {FLOOR}")

    br = hist_df[hist_df["round"] == best_round]
    if not br.empty:
        bx = int(br["n_features"].values[0])
        by = float(br["metric"].values[0])
        ax.scatter([bx], [by], color="#e74c3c", s=140, zorder=5,
                   label=f"Best: {by:.4f}  ({bx} features)")
        ax.annotate(f"Best\n{by:.4f}\n{bx} feat",
                    (bx, by), xytext=(bx + 2, by - 0.015),
                    fontsize=9, color="#c0392b", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#c0392b"))

    ax.invert_xaxis()
    metric_label = "Pearson r" if metric_kind == "pearsonr" else "Spearman ρ"
    ax.set_xlabel("Number of remaining features  →  fewer", fontsize=11)
    ax.set_ylabel(f"Per-family {metric_label}  (test set)", fontsize=11)
    ax.set_title(
        f"SBFE with Retraining  [{label}]\n"
        f"Permutation importance selection  |  Floor={FLOOR}  |  Tol={TOLERANCE}",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(alpha=0.25)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    plt.tight_layout()
    out = out_dir / "sbfe_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {out}")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SBFE with retraining")
    parser.add_argument("--dataset", choices=["balibase", "orthomam"], required=True)
    parser.add_argument("--model",   choices=["model1", "model2"],      required=True)
    parser.add_argument("--seed",    type=int, default=SPLIT_SEED,
                        help="Random seed for train/test family split")
    parser.add_argument("--full",    action="store_true",
                        help="Disable floor/tolerance early stopping; run all the way down to 1 feature")
    args = parser.parse_args()
    run_sbfe(args.dataset, args.model, split_seed=args.seed, full_run=args.full)


if __name__ == "__main__":
    main()
