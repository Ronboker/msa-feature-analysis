"""
Runs the SAME MODEL2 config N times on ONE features file, changing ONLY
random_state each time (so a different random 80/20 split of the 340
families lands in train vs test). This checks whether a result is a real,
stable signal or just luck of which families happened to end up in the
test set for one particular split.

For speed across N full runs, this disables the extras that don't affect
the metrics (SHAP, saved plots, saved model, saved scaled csv) - only the
metrics themselves are collected.

Usage:
    python run_stability.py <features_file> [--n 5] [--quick]

Examples:
    python run_stability.py merged_features.csv
    python run_stability.py ron_feature_experiment_full/baseline_only.csv
    python run_stability.py no_sop_experiment/no_sop_plus_ron.csv --n 5

Output:
    <name>_stability.json  - every run's metrics + mean/std summary
"""
import sys
import gc
import json
import logging
import statistics
from pathlib import Path

import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sp_alternative"))

from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig, ShapExplainConfig
from dl_model.pipeline.experiment import RegressionExperiment

logging.basicConfig(level=logging.INFO)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    sys.exit("Usage: python run_stability.py <features_file> [--n 5] [--quick]")
FEATURES_FILE = args[0]

QUICK = "--quick" in sys.argv
EPOCHS = 3 if QUICK else 50

N = 5
if "--n" in sys.argv:
    N = int(sys.argv[sys.argv.index("--n") + 1])

SEEDS = [12345, 1, 2, 3, 4, 5, 6, 7, 8, 9][:N]  # 12345 first - matches the single-run results already collected

name = Path(FEATURES_FILE).stem
OUT_JSON = f"{name}_stability.json"

METRIC_KEYS = ["pearson_r", "avg_per_msa_corr", "median_per_msa_corr",
               "avg_per_msa_topk_corr", "top50_percentage", "mse", "test_loss", "val_loss"]

runs = []
for i, seed in enumerate(SEEDS, 1):
    print(f"\n{'='*60}\nrun {i}/{len(SEEDS)} - {FEATURES_FILE} - random_state={seed}\n{'='*60}")

    data_cfg = DataConfig(
        features_file=FEATURES_FILE,
        true_score_name="dseq_from_true",
        test_size=0.2,
        deduplicated=False,
        empirical=False,
        min_rows_per_code_after_dedup=1,
        number_of_msas_threshold_simulated=1,
        number_of_msas_threshold_empirical=1,
        random_state=seed,
    )
    feat_cfg = FeatureConfig(
        mode=1, remove_correlated_features=False,
        scaler_type_features="rank", scaler_type_labels="rank",
    )
    train_cfg = TrainConfig(
        epochs=EPOCHS, batch_size=32, learning_rate=0.0022,
        neurons=(64, 128, 64, 512), dropout_rate=0.24,
        regularizer_name="l2", l2=1.65e-5,
        loss_fn="custom_mse", alpha=0, eps=0, top_k=8, ranking_weight=1.33, margin=0.0,
        batch_generation="custom", repeats=1, mixed_portion=0.0, per_aligner=False,
    )
    out_cfg = OutputConfig(
        out_dir=f"models/stability/{name}_seed{seed}",
        run_id=f"{name}_seed{seed}",
        verbose=False,
        save_model=False, save_scaled_csv=False, save_predictions_csv=False,
        save_plots=False, save_scaler=False,
    )
    explain_cfg = ShapExplainConfig(enabled=False)

    exp = RegressionExperiment(data_cfg, feat_cfg, train_cfg, out_cfg, explain_cfg)
    out = exp.run()
    m = out["metrics"]
    m["random_state"] = seed
    runs.append(m)
    print(f"-> pearson_r={m['pearson_r']:.4f}  top50%={m['top50_percentage']:.2f}  val_loss={m['val_loss']:.4f}")

    # each iteration above builds a brand-new Keras model in this same
    # process without ever releasing the previous one - clear_session()
    # drops TensorFlow's global graph/state, and gc.collect() then frees
    # the now-unreferenced Python objects (the experiment, its model, its
    # data). Without this, every next seed gets slower than the last as
    # memory from all earlier models keeps piling up.
    del exp
    tf.keras.backend.clear_session()
    gc.collect()

summary = {}
for key in METRIC_KEYS:
    vals = [r[key] for r in runs]
    summary[key] = {
        "mean": statistics.mean(vals),
        "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
    }

result = {"features_file": FEATURES_FILE, "seeds": SEEDS, "runs": runs, "summary": summary}
with open(OUT_JSON, "w") as f:
    json.dump(result, f, indent=2, default=str)

print(f"\n{'='*60}\n=== stability summary over {len(SEEDS)} seeds ({FEATURES_FILE}) ===")
for key in METRIC_KEYS:
    s = summary[key]
    print(f"{key:<26} mean={s['mean']:.4f}  std={s['std']:.4f}  range=[{s['min']:.4f}, {s['max']:.4f}]")
print(f"\nSaved to {OUT_JSON}")
