"""
Green Features Test
===================
Compares performance: all features vs green features only.
Runs TWO models in parallel:
  - RF  : trained fresh with 5-fold GroupKFold CV
  - DL  : pre-trained BAliBASE model (green = zero-out non-green features)

Green = LOFO features where Performance_Drop > 0.
Safe to run in parallel with balibase_full_analysis.py (~15 min).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.pipeline.pretrained_predictor import _load_scaler, _load_model
from dl_model.data_processing.io import read_features
from dl_model.data_processing.preprocess import DatasetPreprocessor
from dl_model.config.config import DataConfig

# ── CONFIG ────────────────────────────────────────────────────────────────────
LAB_ROOT   = Path(__file__).resolve().parents[2]
DATA_FILE  = LAB_ROOT / "balibase_features_w_aligner_090426.csv"
LOFO_CSV   = Path(__file__).parent / "ablation_output" / "lofo" / "lofo_balibase.csv"
MODEL_PATH = PROJECT_ROOT / "dl_model/input/balibase_model2/regressor_model_0_mode1_dseq_from_true.keras"
SCALER_PATH= PROJECT_ROOT / "dl_model/input/balibase_model2/scaler_0_mode1_dseq_from_true.pkl"

TARGET_COL = "dseq_from_true"
GROUP_COL  = "code1"
DROP_COLS  = {"code", "aligner", "ssp_from_true", "dpos_from_true"}

N_FOLDS   = 5
N_SAMPLE  = 50_000
SEED      = 42
RF_PARAMS = dict(n_estimators=150, max_features=0.5, random_state=SEED, n_jobs=-1)

GREEN_FEATURES = None  # None = auto-load from LOFO CSV (Performance_Drop > 0)
# ─────────────────────────────────────────────────────────────────────────────


def load_raw_data():
    """Load and subsample raw data (for RF)."""
    raw = pd.read_csv(DATA_FILE, low_memory=False)
    raw[GROUP_COL] = raw[GROUP_COL].astype(str)
    if N_SAMPLE and N_SAMPLE < len(raw):
        frac = N_SAMPLE / len(raw)
        raw = (raw.groupby(GROUP_COL, group_keys=False)
                  .apply(lambda g: g.sample(frac=frac, random_state=SEED)
                                    if len(g) > 1 else g,
                         include_groups=True)
                  .reset_index(drop=True))
    drop = DROP_COLS | {TARGET_COL, GROUP_COL}
    feat_cols = [c for c in raw.columns if c not in drop]
    X = raw[feat_cols].select_dtypes(include=[np.number]).fillna(
        raw[feat_cols].select_dtypes(include=[np.number]).mean()
    )
    y      = raw[TARGET_COL].values.astype(np.float32)
    groups = raw[GROUP_COL].values
    return X, y, groups


def load_dl_data():
    """Load and scale data using the BAliBASE DL scaler."""
    df_raw = read_features(str(DATA_FILE))
    cfg    = DataConfig(features_file=str(DATA_FILE),
                        true_score_name=TARGET_COL,
                        test_size=0.0, predict_mode=True)
    df     = DatasetPreprocessor(cfg).preprocess(df_raw)
    scaler = _load_scaler(str(SCALER_PATH), "rank")
    X_scaled = scaler.transform(df).astype("float32")
    feat_names = list(scaler.feature_names)

    df[GROUP_COL] = df[GROUP_COL].astype(str)
    y      = df[TARGET_COL].values.astype("float32")
    groups = df[GROUP_COL].values

    # subsample same rows
    if N_SAMPLE and N_SAMPLE < len(y):
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(y), N_SAMPLE, replace=False)
        X_scaled = X_scaled[idx]
        y        = y[idx]
        groups   = groups[idx]

    return X_scaled, y, groups, feat_names


# ── RF ────────────────────────────────────────────────────────────────────────

def rf_cv_r(X_arr, y, groups, label):
    gkf = GroupKFold(n_splits=N_FOLDS)
    rs  = []
    for fold, (tr, te) in enumerate(gkf.split(X_arr, y, groups), 1):
        rf = RandomForestRegressor(**RF_PARAMS)
        rf.fit(X_arr[tr], y[tr])
        r, _ = pearsonr(y[te], rf.predict(X_arr[te]))
        rs.append(r)
        print(f"  RF {label}  fold {fold}/5  r={r:.4f}")
    mean_r = float(np.mean(rs))
    print(f"  → mean r = {mean_r:.4f}\n")
    return mean_r


# ── DL ────────────────────────────────────────────────────────────────────────

def dl_r(X_scaled, y, feat_names, green, model, label):
    """Run pre-trained DL model. For green-only: zero out non-green features."""
    X_in = X_scaled.copy()
    if green is not None:
        non_green_idx = [i for i, f in enumerate(feat_names) if f not in set(green)]
        X_in[:, non_green_idx] = 0.0
    y_hat = model.predict(X_in, verbose=0).flatten()
    r, _  = pearsonr(y, y_hat)
    print(f"  DL {label}: r={r:.4f}")
    return r


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    green = GREEN_FEATURES
    if green is None:
        lofo  = pd.read_csv(LOFO_CSV)
        green = lofo[lofo["Performance_Drop"] > 0]["Feature"].tolist()

    print("=" * 62)
    print("Green Features Test  [BAliBASE]")
    print(f"  N_SAMPLE={N_SAMPLE:,}  |  RF n_est={RF_PARAMS['n_estimators']}"
          f"  |  {N_FOLDS}-fold GroupKFold")
    print("=" * 62)
    print(f"\nGreen features ({len(green)}):")
    for f in green:
        print(f"  • {f}")

    # ── RF test ───────────────────────────────────────────────────────────────
    print("\n─── RF ───────────────────────────────────────────────────")
    print("Loading raw data …")
    X, y_rf, groups = load_raw_data()
    print(f"  {X.shape[0]:,} rows × {X.shape[1]} features\n")

    missing = [f for f in green if f not in X.columns]
    if missing:
        print(f"  WARNING — missing from data: {missing}")
    green_rf = [f for f in green if f in X.columns]

    print(f"Config A — RF all features ({X.shape[1]})")
    r_rf_all = rf_cv_r(X.values.astype(np.float32), y_rf, groups, "ALL  ")

    print(f"Config B — RF green only ({len(green_rf)})")
    r_rf_green = rf_cv_r(X[green_rf].values.astype(np.float32), y_rf, groups, "GREEN")

    # ── DL test ───────────────────────────────────────────────────────────────
    print("─── DL (pre-trained BAliBASE model) ─────────────────────")
    print("Loading scaled data + model …")
    X_scaled, y_dl, _, feat_names = load_dl_data()
    model = _load_model(str(MODEL_PATH))
    print(f"  {X_scaled.shape[0]:,} rows × {X_scaled.shape[1]} features\n")

    green_dl = [f for f in green if f in feat_names]

    print("Config A — DL all features")
    r_dl_all   = dl_r(X_scaled, y_dl, feat_names, None,     model, "ALL  ")

    print("Config B — DL green only (non-green zeroed out)")
    r_dl_green = dl_r(X_scaled, y_dl, feat_names, green_dl, model, "GREEN")

    # ── Summary ───────────────────────────────────────────────────────────────
    pct = 100 * (1 - len(green_rf) / X.shape[1])
    print(f"\n{'='*62}")
    print(f"{'Model':<10} {'Config':<25} {'r':>8}  {'Δ':>8}")
    print(f"{'─'*62}")
    print(f"{'RF':<10} {'All features ('+str(X.shape[1])+')':<25} {r_rf_all:>8.4f}")
    print(f"{'RF':<10} {'Green only ('+str(len(green_rf))+')':<25} {r_rf_green:>8.4f}  {r_rf_green-r_rf_all:>+8.4f}")
    print(f"{'DL':<10} {'All features ('+str(len(feat_names))+')':<25} {r_dl_all:>8.4f}")
    print(f"{'DL':<10} {'Green only ('+str(len(green_dl))+')':<25} {r_dl_green:>8.4f}  {r_dl_green-r_dl_all:>+8.4f}")
    print(f"{'─'*62}")
    print(f"  Feature reduction: {X.shape[1]} → {len(green_rf)}  ({pct:.1f}% removed)")
    print(f"{'='*62}")


if __name__ == "__main__":
    main()
