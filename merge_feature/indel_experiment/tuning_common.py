"""Shared settings for run_optuna.py / run_tuned.py (same data, split and loss as run_fair.py, Model 2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "sp_alternative"))
from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig  # noqa: E402

CSV_DIR = "../../../csv"
DATASETS = {   # same files as run_fair.py
    "model_d": f"{CSV_DIR}/Model_D.csv",
    "model_a": f"{CSV_DIR}/Model_A.csv",
    "model_c": f"{CSV_DIR}/Model_C.csv",
    "model_a_dayhoff": f"{CSV_DIR}/aa_groups_A/Model_A_dayhoff.csv",
    "model_d_nosubst": f"{CSV_DIR}/replace_unweighted_sop/Model_D_noSubstSoP.csv",
    "model_d_subst2pairs": f"{CSV_DIR}/replace_unweighted_sop/Model_D_subst2pairs.csv",
    "model_d_unw2pairs": f"{CSV_DIR}/replace_unw16_sop/Model_D_unw2pairs.csv",
}

# run_fair.py defaults (found earlier by Optuna for the original 153-feature set)
DEFAULT_HP = dict(neurons=(64, 128, 64, 512), dropout_rate=0.24, learning_rate=0.0022, batch_size=32,
                  regularizer_name="l2", l1=0.0, l2=1.65e-5)


def data_cfg(name, seed):
    return DataConfig(features_file=DATASETS[name], true_score_name="dseq_from_true", test_size=0.2,
                      deduplicated=False, empirical=False, min_rows_per_code_after_dedup=1,
                      number_of_msas_threshold_simulated=1, number_of_msas_threshold_empirical=1,
                      random_state=seed, split_by_family_id=True)


def feat_cfg():
    return FeatureConfig(mode=1, remove_correlated_features=False,
                         scaler_type_features="rank", scaler_type_labels="rank")


def train_cfg(hp, epochs=50):
    # loss settings fixed to run_fair.py's, only the network / regularization / optimizer is tuned
    return TrainConfig(epochs=epochs, batch_size=hp["batch_size"], learning_rate=hp["learning_rate"],
                       neurons=tuple(hp["neurons"]), dropout_rate=hp["dropout_rate"],
                       regularizer_name=hp["regularizer_name"], l1=hp["l1"], l2=hp["l2"],
                       loss_fn="custom_mse", alpha=0, eps=0, top_k=8, ranking_weight=1.33, margin=0.0,
                       batch_generation="custom", repeats=1, mixed_portion=0.0, per_aligner=False)


def out_cfg(tag, seed, save_predictions=True):
    return OutputConfig(out_dir=f"models/{tag}_seed{seed}", run_id=f"{tag}_seed{seed}", verbose=False,
                        save_model=False, save_scaled_csv=False, save_predictions_csv=save_predictions,
                        save_plots=False, save_scaler=False, save_features_csv=False)
