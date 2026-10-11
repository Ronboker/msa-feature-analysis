"""
Fair 3-way comparison, all on the SAME 341 orthomam families / 544,638 MSAs
(built by prepare_comparison_datasets.py):

  baseline  -> baseline_only.csv         (the ~155 handcrafted features)
  ron_only  -> ron_only.csv              (ONLY the 231 pair-count columns)
  combined  -> combined_same_rows.csv    (155 handcrafted + 231 pair-count)

Uses the lab's own training pipeline (dl_model.pipeline.experiment.RegressionExperiment)
unmodified, so results are directly comparable to the paper/production numbers.
Same DataConfig/TrainConfig/random_state for all three runs -> identical
train/test family split every time, so the ONLY thing that differs between
runs is which feature columns are available to the model.

For 'ron_only', taxa_num is also excluded from the model's input features
(it's only kept in the CSV because the pipeline's family-balancing step
needs it) - otherwise it would sneak taxa_num in as a 232nd "extra" feature
and the run would no longer be a pure "only the pair-count feature" test.

Usage:
    python run_comparison.py            # quick pilot (few epochs)
    python run_comparison.py --full     # full run (matches paper hyperparameters)
"""
import sys
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sp_alternative"))

from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig, ShapExplainConfig
from dl_model.pipeline.experiment import RegressionExperiment

logging.basicConfig(level=logging.INFO)

FULL = "--full" in sys.argv
EPOCHS = 20 if FULL else 3

VARIANTS = {
    "baseline": "baseline_only.csv",
    "ron_only": "ron_only.csv",
    "combined": "combined_same_rows.csv",
}

all_metrics = {}

for name, features_file in VARIANTS.items():
    print(f"\n=== Running variant: {name} ({features_file}) ===")

    data_cfg = DataConfig(
        features_file=features_file,
        true_score_name="dseq_from_true",
        test_size=0.2,
        deduplicated=False,
        empirical=False,
        min_rows_per_code_after_dedup=1,
        number_of_msas_threshold_simulated=1,
        number_of_msas_threshold_empirical=1,
        random_state=12345,   # SAME seed every variant -> identical train/test family split
    )

    feat_cfg = FeatureConfig(
        mode=1,
        remove_correlated_features=False,
        scaler_type_features="rank",
        scaler_type_labels="rank",
    )

    train_cfg = TrainConfig(
        epochs=EPOCHS,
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
        out_dir=f"models/{name}",
        run_id=name,
        verbose=True,
        save_model=True,
        save_scaled_csv=False,
        save_predictions_csv=True,
        save_plots=False,
        save_scaler=True,
    )

    explain_cfg = ShapExplainConfig(enabled=False)

    exp = RegressionExperiment(data_cfg, feat_cfg, train_cfg, out_cfg, explain_cfg)

    if name == "ron_only":
        # exclude taxa_num from the model's inputs too - it's only in the CSV
        # for the pipeline's own balancing step, not as part of "my feature"
        exp.selector.DROP_COLS = exp.selector.DROP_COLS + ["taxa_num"]

    out = exp.run()
    all_metrics[name] = out["metrics"]
    print(f"=== {name} metrics ===")
    print(json.dumps(out["metrics"], indent=2, default=str))

print("\n\n=========== SUMMARY (same 341 families / same train-test split) ===========")
print(f"{'variant':<10} {'pearson_r':>10} {'mse':>10} {'val_loss':>10} {'top50_pct':>10}")
for name, m in all_metrics.items():
    print(f"{name:<10} {float(m['pearson_r']):>10.4f} {float(m['mse']):>10.4f} "
          f"{float(m['val_loss']):>10.4f} {float(m['top50_percentage']):>10.2f}")

with open("comparison_summary.json", "w") as f:
    json.dump(all_metrics, f, indent=2, default=str)
print("\nSaved full metrics to comparison_summary.json")
