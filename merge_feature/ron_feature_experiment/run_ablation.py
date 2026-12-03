"""First pair-count experiment: trains Model 1 with or without the pair counts.
Early experiment, superseded by merge_feature/indel_experiment/run_history.py.
Usage: python run_ablation.py with_ron | without_ron
"""
import sys
import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2] / "sp_alternative"   # link made by setup_project.py
sys.path.insert(0, str(PROJECT_ROOT))

from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig, ShapExplainConfig
from dl_model.pipeline.experiment import RegressionExperiment

logging.basicConfig(level=logging.INFO)

BASE = Path(__file__).resolve().parent

variant = sys.argv[1]  # "with_ron" or "without_ron"
features_file = BASE / "features" / f"features_{variant}.csv"

data_cfg = DataConfig(
    features_file=str(features_file),
    true_score_name="dseq_from_true",
    test_size=0.2,
    deduplicated=False,
    empirical=False,
    min_rows_per_code_after_dedup=1,
    number_of_msas_threshold_simulated=1,
    number_of_msas_threshold_empirical=1,
    random_state=12345,
)

feat_cfg = FeatureConfig(
    mode=1,
    remove_correlated_features=False,
    scaler_type_features="rank",
    scaler_type_labels="rank",
)

train_cfg = TrainConfig(
    epochs=20,
    batch_size=64,
    learning_rate=0.001,
    neurons=(64, 64, 32, 16),
    dropout_rate=0.1,
    regularizer_name="l1_l2",
    l1=2.77e-6,
    l2=1.03e-5,
    loss_fn="mse",
    batch_generation="standard",
)

out_cfg = OutputConfig(
    out_dir=str(BASE / "models" / variant),
    run_id=variant,
    verbose=True,
    save_model=True,
    save_scaled_csv=False,
    save_predictions_csv=True,
    save_plots=False,
    save_scaler=True,
)

explain_cfg = ShapExplainConfig(enabled=False)

exp = RegressionExperiment(data_cfg, feat_cfg, train_cfg, out_cfg, explain_cfg)
out = exp.run()
print("=== METRICS", variant, "===")
print(out["metrics"])
