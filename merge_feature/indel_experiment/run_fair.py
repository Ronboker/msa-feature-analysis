"""
Trains Model 1 or Model 2 of Serok et al. (2026) on one feature table, over several seeds.

split_by_family_id=True, so for a given seed every feature table gets exactly the
same train / validation / test families (the split does not depend on the row
order of the CSV). This makes the comparison between feature sets fair.
The network and its settings are the paper's; only the input table changes.

Main tables (in LAB1/csv/, see export_full_csvs.py):
  merged_features  - all features (SoP + 231 pairs)
  baseline_only    - handcrafted features incl. SoP, no pairs
  model_a          - SoP indel part only (sp_go/sp_ge) + 231 pairs
  model_b          - SoP indel part only (sp_go/sp_ge) + 21 gap pairs
  model_c          - no SoP at all + 231 pairs (= no_sop_plus_ron, fair split)
  model_d          - merged minus the 231 pairs (all SoP, no pairs) - same data as merged

Configs:
  model2 (default) - ranking alternative MSAs: custom_mse loss, custom batches
                     (one MSA-batch per mini-batch), rank scalers
  model1           - standard regression: mse loss, standard batches, standard scalers

Per seed it saves metrics + predictions (for pick_best_vs_sop.py / analyze_fair.py)
under models/<tag>_seed<seed>/, and writes results/<tag>_fair.json with every
run's metrics and the mean/std summary. <tag> is <name> for model2 and
<name>_model1 for model1.

Usage:
    python run_fair.py <name> [--config model1|model2] [--n 5] [--seeds 5,6,7,8,9] [--quick]
    --quick: 3 epochs, 1 seed, separate output - only to test that the script runs.
"""
import gc
import json
import logging
import os
import statistics
import sys
from pathlib import Path

import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "sp_alternative"))

from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig, ShapExplainConfig
from dl_model.pipeline.experiment import RegressionExperiment

logging.basicConfig(level=logging.INFO)

# the full feature tables live outside the repository, in LAB1/csv/
CSV_DIR = "../../../csv"
DATASETS = {
    "merged_features": f"{CSV_DIR}/merged_features_ordered.csv",
    "baseline_only": f"{CSV_DIR}/orthomam_first_model.csv",
    "model_a": f"{CSV_DIR}/Model_A.csv",
    "model_b": f"{CSV_DIR}/Model_B.csv",
    "model_c": f"{CSV_DIR}/Model_C.csv",
    "model_d": f"{CSV_DIR}/Model_D.csv",
    # Model_A reduced 300 -> 125 features by correlation clusters (csv/clustered_A/build_clusters_A.py)
    "model_a_rep": f"{CSV_DIR}/clustered_A/Model_A_cluster_rep.csv",
    "model_a_mean": f"{CSV_DIR}/clustered_A/Model_A_cluster_mean.csv",
    # Model_A with the 231 pairs replaced by amino-acid GROUP pair counts (csv/aa_groups_A/build_aa_groups_A.py)
    "model_a_hp": f"{CSV_DIR}/aa_groups_A/Model_A_hp.csv",            # hydrophobic vs polar: 6 group features
    "model_a_dayhoff": f"{CSV_DIR}/aa_groups_A/Model_A_dayhoff.csv",  # 6 Dayhoff groups: 28 group features
    # Model_D (153 features incl. 88 SoP) + amino-acid group pair counts (csv/aa_groups_A/build_aa_groups_D.py)
    "model_d_hp": f"{CSV_DIR}/aa_groups_A/Model_D_hp.csv",            # 153 + 6
    "model_d_dayhoff": f"{CSV_DIR}/aa_groups_A/Model_D_dayhoff.csv",  # 153 + 28
    "model_fs_top10": f"{CSV_DIR}/forward_selection/Model_fs_top10.csv",  # first 10 features of Ridge forward selection (analysis/03_linear_models/forward_selection)
    "model_fs_top20": f"{CSV_DIR}/forward_selection/Model_fs_top20.csv",  # first 20 features of Ridge forward selection (analysis/03_linear_models/forward_selection)
    "model_fs_top40": f"{CSV_DIR}/forward_selection/Model_fs_top40.csv",  # first 40 features of Ridge forward selection (analysis/03_linear_models/forward_selection)
    "model_fs_top60": f"{CSV_DIR}/forward_selection/Model_fs_top60.csv",  # first 60 features of Ridge forward selection (analysis/03_linear_models/forward_selection)
    # can the pairs replace the 12 substitution-only SoP features (match / mismatch)? (csv/replace_unweighted_sop)
    "model_d_nosubst": f"{CSV_DIR}/replace_unweighted_sop/Model_D_noSubstSoP.csv",          # D-NoSubSoP (141)
    "model_d_nounw": f"{CSV_DIR}/replace_unw16_sop/Model_D_noUnwSoP.csv",      # D - 16 (137)
    "model_d_unw2pairs": f"{CSV_DIR}/replace_unw16_sop/Model_D_unw2pairs.csv",  # D - 16 + 231 pairs (368)
    "model_d_gappos": f"{CSV_DIR}/gap_position/Model_D_gappos.csv",   # D + 14 gap-position features (173)
    "model_d_subst2pairs": f"{CSV_DIR}/replace_unweighted_sop/Model_D_subst2pairs.csv",     # E: D-NoSubSoP + 231 pairs (372)
    "model_d_subst2dayhoff": f"{CSV_DIR}/replace_unweighted_sop/Model_D_subst2dayhoff.csv", # D-NoSubSoP + 28 Dayhoff (169)
    # merged + 32 GNN embedding columns (built by ../gnn_poc/build_gnn_features.py)
    "merged_gnn": f"{CSV_DIR}/merged_features_gnn.csv",
    # GNN proof of concept - run from merge_feature/gnn_poc/ (see build_poc.py)
    "poc_base": "poc_base.csv",
    "poc_gnn": "poc_gnn.csv",
}

# only the settings that differ between the two configs; everything else is shared
CONFIGS = {
    "model2": dict(loss_fn="custom_mse", batch_generation="custom", scaler="rank"),
    "model1": dict(loss_fn="mse", batch_generation="standard", scaler="standard"),
}

USAGE = f"Usage: python run_fair.py <{'|'.join(DATASETS)}> [--config model1|model2] [--n 5] [--seeds 5,6,7] [--quick]"


def flag_value(flag: str, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


flag_values = {flag_value(f, None) for f in ("--n", "--config", "--seeds")}
args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in flag_values]
if not args or args[0] not in DATASETS:
    sys.exit(USAGE)
NAME = args[0]
FEATURES_FILE = DATASETS[NAME]

CONFIG = flag_value("--config", "model2")
if CONFIG not in CONFIGS:
    sys.exit(USAGE)
cfg = CONFIGS[CONFIG]

QUICK = "--quick" in sys.argv
EPOCHS = 3 if QUICK else 50
N = int(flag_value("--n", 5))
SEEDS = [12345, 1, 2, 3, 4, 5, 6, 7, 8, 9][:N]
# --seeds 5,6,7,8,9 runs only those seeds (e.g. to extend an earlier 5-seed run to 10 without
# re-running it); results then go to a separate file <tag>_seeds<first>-<last>_fair.json
SEEDS_ARG = flag_value("--seeds", None)
if SEEDS_ARG:
    SEEDS = [int(x) for x in SEEDS_ARG.split(",")]
TAG = NAME if CONFIG == "model2" else f"{NAME}_{CONFIG}"
if SEEDS_ARG:
    TAG += f"_seeds{SEEDS[0]}-{SEEDS[-1]}"
if QUICK:
    TAG += "_quick"

METRIC_KEYS = ["pearson_r", "avg_per_msa_corr", "median_per_msa_corr",
               "avg_per_msa_topk_corr", "top50_percentage", "mse", "test_loss", "val_loss"]

runs = []
for i, seed in enumerate(SEEDS, 1):
    print(f"\n{'=' * 60}\nrun {i}/{len(SEEDS)} - {NAME} [{CONFIG}] ({FEATURES_FILE}) - random_state={seed}\n{'=' * 60}",
          flush=True)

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
        split_by_family_id=True,
    )
    feat_cfg = FeatureConfig(
        mode=1, remove_correlated_features=False,
        scaler_type_features=cfg["scaler"], scaler_type_labels=cfg["scaler"],
    )
    train_cfg = TrainConfig(
        epochs=EPOCHS, batch_size=32, learning_rate=0.0022,
        neurons=(64, 128, 64, 512), dropout_rate=0.24,
        regularizer_name="l2", l2=1.65e-5,
        loss_fn=cfg["loss_fn"], alpha=0, eps=0, top_k=8, ranking_weight=1.33, margin=0.0,
        batch_generation=cfg["batch_generation"], repeats=1, mixed_portion=0.0, per_aligner=False,
    )
    out_cfg = OutputConfig(
        out_dir=f"models/{TAG}_seed{seed}",
        run_id=f"{TAG}_seed{seed}",
        verbose=False,
        save_model=False, save_scaled_csv=False, save_predictions_csv=True,
        save_plots=False, save_scaler=False,
        save_features_csv=False,  # a 0.5-1 GB copy of the input per seed - not needed
    )
    explain_cfg = ShapExplainConfig(enabled=False)

    exp = RegressionExperiment(data_cfg, feat_cfg, train_cfg, out_cfg, explain_cfg)
    m = exp.run()["metrics"]
    m["random_state"] = seed
    runs.append(m)
    print(f"-> pearson_r={m['pearson_r']:.4f}  top50%={m['top50_percentage']:.2f}  val_loss={m['val_loss']:.4f}",
          flush=True)

    # free the previous model before building the next one (Keras leaks memory otherwise)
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

Path("results").mkdir(exist_ok=True)
out_json = f"results/{TAG}_fair.json"
with open(out_json, "w") as f:
    json.dump({"features_file": FEATURES_FILE, "config": CONFIG, "seeds": SEEDS, "runs": runs, "summary": summary},
              f, indent=2, default=str)

print(f"\n{'=' * 60}\n=== {NAME} [{CONFIG}]: summary over {len(SEEDS)} seeds ===")
for key in METRIC_KEYS:
    s = summary[key]
    print(f"{key:<26} mean={s['mean']:.4f}  std={s['std']:.4f}  range=[{s['min']:.4f}, {s['max']:.4f}]")
print(f"\nSaved to {out_json}")
