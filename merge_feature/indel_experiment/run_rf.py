"""
Random forest instead of the neural network, everything else the same (report 4.3.3).

Same data, same family split, same rank scaling inside each MSA-batch, same metrics and the same
prediction files as run_fair.py (Model 2 setup) - only the learner is swapped: Trainer.fit_predict is
replaced at runtime by a RandomForestRegressor (nothing in dl_model is changed).
  - The forest is trained on the train families only; the validation families (same split as the network,
    model_train.py: train_test_split(..., random_state=42)) are held out, so train / validation / test
    scores are comparable with run_history.py (overfitting check).
  - Why: if Model A is also below Model D with a completely different learner, the gap comes from the
    features (missing information), not from the network or its hyper-parameters.
Writes models/<name>_rf_seed<seed>/ (predictions, so paper_metrics.py works on them),
results/<name>_rf.json, results/rf_feature_importance_<name>.csv
Usage: python run_rf.py <name> [--seeds 12345,1,2] [--quick]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "sp_alternative"))
from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig, ShapExplainConfig
from dl_model.config.constants import CODE_COL
from dl_model.pipeline.experiment import RegressionExperiment
from dl_model.modeling import model_train
from dl_model.evaluation.metrics import per_msa_correlations, top50_percentage

CSV_DIR = "../../../csv"
DATASETS = {"baseline_only": f"{CSV_DIR}/orthomam_first_model.csv", "merged_features": f"{CSV_DIR}/merged_features_ordered.csv",
            "model_a": f"{CSV_DIR}/Model_A.csv", "model_b": f"{CSV_DIR}/Model_B.csv",
            "model_c": f"{CSV_DIR}/Model_C.csv", "model_d": f"{CSV_DIR}/Model_D.csv",
            # Model E and E-LearnedSoP (one learned-SoP feature instead of the 231 pairs, as in run_history.py)
            "model_e": f"{CSV_DIR}/replace_unweighted_sop/Model_D_subst2pairs.csv",
            "model_e_learned": f"{CSV_DIR}/replace_unweighted_sop/Model_D_subst2pairs.csv",
            # BAliBASE (empirical, trained separately)
            "balibase_d": "../../../the data/balibase_features_w_aligner_090426.csv",
            "balibase_e": f"{CSV_DIR}/balibase/BAliBASE_Model_E.csv",
            "balibase_e_learned": f"{CSV_DIR}/balibase/BAliBASE_Model_E.csv",
            "balibase_a": f"{CSV_DIR}/balibase/BAliBASE_Model_A.csv"}
if len(sys.argv) < 2 or sys.argv[1] not in DATASETS:
    sys.exit(f"Usage: python run_rf.py <{'|'.join(DATASETS)}> [--seeds 12345,1,2] [--quick]")
NAME = sys.argv[1]
QUICK = "--quick" in sys.argv
SEEDS = [int(x) for x in sys.argv[sys.argv.index("--seeds") + 1].split(",")] if "--seeds" in sys.argv else [12345, 1, 2]
if QUICK:
    SEEDS = SEEDS[:1]
TAG = f"{NAME}_rf" + ("_quick" if QUICK else "")
RF = dict(n_estimators=20 if QUICK else 300, min_samples_leaf=50, max_features=0.33, max_samples=0.2, n_jobs=-1)
EXTRA = {}
import re
from dl_model.data_processing import scaling as _scaling
_orig_ftx = _scaling.FeatureScaler.fit_transform_X
NAMES = {}


def _capture(self, *a, **k):
    out = _orig_ftx(self, *a, **k)
    NAMES["names"] = [re.sub(r"_(rank|zscore|scaled)$", "", str(n)) for n in self.feature_names_out]
    return out


_scaling.FeatureScaler.fit_transform_X = _capture


def learned_sop(X, Xte, y, fit_rows):
    """replace the 231 pair columns by one Ridge-learned substitution score (210 aa pairs, fitted on fit_rows)"""
    from sklearn.linear_model import Ridge
    names = NAMES["names"]
    pairs = np.array([i for i, n in enumerate(names) if re.match(r"^[a-z\-]_[a-z\-]$", n)])
    aa = np.array([i for i in pairs if "-" not in names[i]])
    others = np.setdiff1d(np.arange(X.shape[1]), pairs)
    rg = Ridge(alpha=10.0).fit(X[np.ix_(np.flatnonzero(fit_rows), aa)], y[fit_rows])
    f, fte = X[:, aa] @ rg.coef_, Xte[:, aa] @ rg.coef_
    mu, sd = f[fit_rows].mean(), f[fit_rows].std() or 1.0
    EXTRA["feat_names"] = [names[i] for i in others] + ["learned_sop"]
    return np.column_stack([X[:, others], (f - mu) / sd]), np.column_stack([Xte[:, others], (fte - mu) / sd])


def scores(pred, y, groups, codes):
    g = pd.Series(np.asarray(groups))
    y = np.asarray(y, dtype=np.float64)
    out = {"mse": float(np.mean((pred - y) ** 2)), "pearson_r": float(pearsonr(y, pred)[0])}
    out.update(per_msa_correlations(g, pd.Series(y), pred, top_k=8))
    out["top50_percentage"] = top50_percentage(g, pd.Series(np.asarray(codes)), pd.Series(y), pred, top_n=50)
    return out


def rf_fit_predict(self, X_train, y_train, X_test, y_test, train_cfg, train_df=None, groups_train=None,
                   aligners_train=None, **kw):
    """used instead of the network's Trainer.fit_predict: fits the forest and returns the same keys"""
    X = np.asarray(X_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.float64)
    g = np.asarray(groups_train)
    codes = train_df[CODE_COL].to_numpy()
    tr_ids, va_ids = train_test_split(groups_train.unique(), test_size=0.2, random_state=42)
    tr, va = np.isin(g, tr_ids), np.isin(g, va_ids)
    if NAME in ("model_e_learned", "balibase_e_learned"):
        X, X_test = learned_sop(X, np.asarray(X_test, dtype=np.float32), y, tr)
        X = X.astype(np.float32)
    t0 = time.time()
    rf = RandomForestRegressor(random_state=EXTRA["seed"], **RF).fit(X[tr], y[tr])
    EXTRA["fit_minutes"] = (time.time() - t0) / 60
    EXTRA["train"] = scores(rf.predict(X[tr]), y[tr], g[tr], codes[tr])
    EXTRA["validation"] = scores(rf.predict(X[va]), y[va], g[va], codes[va])
    EXTRA["importance"] = rf.feature_importances_
    y_pred = rf.predict(np.asarray(X_test, dtype=np.float32)).astype(np.float64)
    yt = np.asarray(y_test, dtype=np.float64)
    r, p = pearsonr(yt, y_pred)
    mse = float(mean_squared_error(yt, y_pred))
    return {"model": rf, "history": None, "test_loss": mse, "val_loss": EXTRA["validation"]["mse"],
            "mse": mse, "pearson_r": float(r), "pearson_p": float(p), "y_pred": y_pred}


model_train.Trainer.fit_predict = rf_fit_predict

out_json = Path(f"results/{TAG}.json")
done = json.loads(out_json.read_text()) if out_json.exists() else {"name": NAME, "rf_params": RF, "runs": {}}
importances = []
for seed in SEEDS:
    if str(seed) in done["runs"]:
        print(f"{NAME} seed {seed}: already done, skipping", flush=True)
        continue
    print(f"\n{'=' * 60}\n{NAME} - Random Forest - random_state={seed}\n{'=' * 60}", flush=True)
    EXTRA.clear()
    EXTRA["seed"] = seed
    data_cfg = DataConfig(features_file=DATASETS[NAME], true_score_name="dseq_from_true", test_size=0.2, deduplicated=False,
                          empirical=NAME.startswith("balibase"), min_rows_per_code_after_dedup=1, number_of_msas_threshold_simulated=1,
                          number_of_msas_threshold_empirical=1, random_state=seed, split_by_family_id=True)
    feat_cfg = FeatureConfig(mode=1, remove_correlated_features=False, scaler_type_features="rank", scaler_type_labels="rank")
    # the network settings are not used by the forest; they are only needed to build the experiment
    train_cfg = TrainConfig(epochs=1, batch_size=32, learning_rate=0.001, neurons=(64, 128, 64, 512), dropout_rate=0.24,
                            regularizer_name="l2", l2=1.65e-5, loss_fn="custom_mse", alpha=0, eps=0, top_k=8,
                            ranking_weight=1.33, margin=0.0, batch_generation="custom", repeats=1, mixed_portion=0.0,
                            per_aligner=False)
    out_cfg = OutputConfig(out_dir=f"models/{TAG}_seed{seed}", run_id=f"{TAG}_seed{seed}", verbose=False, save_model=False,
                           save_scaled_csv=False, save_predictions_csv=True, save_plots=False, save_scaler=False,
                           save_features_csv=False)
    exp = RegressionExperiment(data_cfg, feat_cfg, train_cfg, out_cfg, ShapExplainConfig(enabled=False))
    m = exp.run()["metrics"]
    fn = exp.scaler.feature_names_out
    names = EXTRA["feat_names"] if "feat_names" in EXTRA else list(fn) if fn is not None and len(fn) == len(EXTRA["importance"]) else [f"f{i}" for i in range(len(EXTRA["importance"]))]
    importances.append(pd.Series(EXTRA["importance"], index=names, name=seed))
    test = {k: m[k] for k in ("mse", "pearson_r", "avg_per_msa_corr", "median_per_msa_corr", "top50_percentage")}
    done["runs"][str(seed)] = {"train": EXTRA["train"], "validation": EXTRA["validation"], "test": test,
                               "fit_minutes": EXTRA["fit_minutes"]}
    out_json.write_text(json.dumps(done, indent=1))
    print(f"-> RF avg per-batch r  train={EXTRA['train']['avg_per_msa_corr']:.4f}  val={EXTRA['validation']['avg_per_msa_corr']:.4f}  "
          f"test={test['avg_per_msa_corr']:.4f}  top50 test={test['top50_percentage']:.1f}  ({EXTRA['fit_minutes']:.1f} min)", flush=True)
    del exp

if importances:
    imp = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
    imp.to_csv(f"results/rf_feature_importance_{TAG}.csv", header=["importance"])
print(f"Saved to {out_json}")
