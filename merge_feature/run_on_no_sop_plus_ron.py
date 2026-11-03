"""
Trains the SAME model (MODEL2 config, same 340 families, same random_state)
on no_sop_experiment/no_sop_plus_ron.csv - ALL SoP-related features removed
(88 columns: sp_match/sp_mismatch/sp_go/sp_ge and every BLOSUM62/PAM250 x
gap-open x gap-extend combination, incl. HENIKOFF/CLUSTAL-weighted variants),
but WITH your 231 pair-count columns and all other baseline features kept
(entropy, gaps, k-mer, branch-length/parsimony, taxa_num, msa_length).

296 features are actually fed to the model (231 pair-count + 63 non-SoP
handcrafted features + taxa_num + msa_length), vs 384 in the full merged run
and 153 in baseline_only - see build_no_sop_dataset.py for the exact column math.

This tests the original hypothesis directly: can your pair-count feature stand
in for the whole SoP family, not just add to it? Compare this run's metrics
against merged_features_metrics.json (SoP + ron together) and
baseline_only_metrics.json (SoP, no ron) to see.

Usage:
    python run_on_no_sop_plus_ron.py            # full official run (50 epochs, early stopping)
    python run_on_no_sop_plus_ron.py --quick     # fast 3-epoch sanity check only
"""
import sys
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sp_alternative"))

from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig, ShapExplainConfig
from dl_model.pipeline.experiment import RegressionExperiment

logging.basicConfig(level=logging.INFO)

QUICK = "--quick" in sys.argv
EPOCHS = 3 if QUICK else 50

data_cfg = DataConfig(
    features_file="no_sop_experiment/no_sop_plus_ron.csv",
    true_score_name="dseq_from_true",
    test_size=0.2,
    deduplicated=False,
    empirical=False,
    min_rows_per_code_after_dedup=1,
    number_of_msas_threshold_simulated=1,
    number_of_msas_threshold_empirical=1,
    random_state=12345,   # SAME seed as the other two runs - keeps the split comparable
)

feat_cfg = FeatureConfig(
    mode=1,
    remove_correlated_features=False,
    scaler_type_features="rank",
    scaler_type_labels="rank",
)

train_cfg = TrainConfig(
    epochs=EPOCHS,
    batch_size=32,
    learning_rate=0.0022,
    neurons=(64, 128, 64, 512),
    dropout_rate=0.24,
    regularizer_name="l2",
    l2=1.65e-5,

    loss_fn="custom_mse",
    alpha=0,
    eps=0,
    top_k=8,
    ranking_weight=1.33,
    margin=0.0,

    batch_generation="custom",   # MODEL2, per README's documented training example
    repeats=1,
    mixed_portion=0.0,
    per_aligner=False,
)

out_cfg = OutputConfig(
    out_dir="models/no_sop_plus_ron",
    run_id="no_sop_plus_ron",
    verbose=True,
    save_model=True,
    save_scaled_csv=True,
    save_predictions_csv=True,
    save_plots=True,
    save_scaler=True,
)

explain_cfg = ShapExplainConfig(enabled=True, sample_n=500)

exp = RegressionExperiment(data_cfg, feat_cfg, train_cfg, out_cfg, explain_cfg)
out = exp.run()

print("\n=== metrics (no SoP features, pair-count feature only) ===")
print(json.dumps(out["metrics"], indent=2, default=str))

with open("no_sop_plus_ron_metrics.json", "w") as f:
    json.dump(out["metrics"], f, indent=2, default=str)
print("\nSaved to no_sop_plus_ron_metrics.json")
