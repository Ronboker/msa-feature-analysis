from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

# the imports below live in the LAB2 root, one level up from this script
LAB2_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB2_ROOT))
from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig
from dl_model.pipeline.experiment import RegressionExperiment
from classes.msa_gnn_service import MSAGNNService
from classes.tree_gnn_service import TreeGNNService


def run_single_experiment(features_file: str, out_dir: str, run_id: str) -> dict:
    # split by family id so both runs test exactly the same families
    data_cfg = DataConfig(features_file=features_file, true_score_name="dseq_from_true", split_by_family_id=True)
    # mode=1 = every column except ids/labels. mode=3 uses a fixed column list without any
    # gnn_* column, so the "with GNN" run would silently train on the same features.
    feat_cfg = FeatureConfig(mode=1)
    train_cfg = TrainConfig(epochs=50, batch_size=32)
    out_cfg = OutputConfig(out_dir=out_dir, run_id=run_id)

    exp = RegressionExperiment(data_cfg, feat_cfg, train_cfg, out_cfg)
    return exp.run()


def main():
    # paths are relative to the LAB2 root
    original_csv = str(LAB2_ROOT.parent / "csv" / "merged_features_ordered.csv")
    out_dir = LAB2_ROOT / "data"
    out_dir.mkdir(exist_ok=True)
    msa_gnn_csv = str(out_dir / "msa_gnn_features.csv")
    tree_gnn_csv = str(out_dir / "tree_gnn_features.csv")
    final_merged_csv = str(out_dir / "merged_features_with_all_gnn.csv")
    msa_directory = str(LAB2_ROOT / "example_data" / "alternative_msas")  # one sub-folder per family (code1)

    print("--- שלב 1: טעינת טבלת המקור ---")
    df_orig = pd.read_csv(original_csv)

    print("\n--- שלב 2: יצירת קובץ פיצ'רים 1 (MSA-GNN) ---")
    msa_service = MSAGNNService(embedding_dim=16, msa_dir=msa_directory)
    msa_service.generate_csv(df_orig, msa_gnn_csv)

    print("\n--- שלב 3: יצירת קובץ פיצ'רים 2 (Tree-GNN) ---")
    tree_service = TreeGNNService(embedding_dim=16, msa_dir=msa_directory)
    tree_service.generate_csv(df_orig, tree_gnn_csv)

    print("\n--- שלב 4: איחוד הקבצים לקובץ חדש ---")
    df_msa = pd.read_csv(msa_gnn_csv)
    df_tree = pd.read_csv(tree_gnn_csv)

    df_merged = pd.merge(df_orig, df_msa, on=["code", "code1"], how="left")
    df_merged = pd.merge(df_merged, df_tree, on=["code", "code1"], how="left")

    df_merged.to_csv(final_merged_csv, index=False)
    print(f"קובץ תוצאת המיזוג הסופית נשמר ב: {final_merged_csv}")

    print("\n--- שלב 5: הרצת מודל הבסיס (Baseline - ללא GNN) ---")
    baseline_results = run_single_experiment(
        features_file=original_csv,
        out_dir="../out_baseline",
        run_id="baseline"
    )

    print("\n--- שלב 6: הרצת המודל המשודרג (עם MSA-GNN + Tree-GNN) ---")
    gnn_results = run_single_experiment(
        features_file=final_merged_csv,
        out_dir="../out_gnn_combined",
        run_id="gnn_combined"
    )

    print("\n==================================================")
    print("           תוצאות השוואת מודלים          ")
    print("==================================================")
    print(f"{'Metric':<20} | {'Baseline':<15} | {'With GNN Features':<15}")
    print("-" * 56)
    print(f"{'MSE':<20} | {baseline_results.get('mse', 0):<15.6f} | {gnn_results.get('mse', 0):<15.6f}")
    print(f"{'Pearson R':<20} | {baseline_results.get('pearson_r', 0):<15.4f} | {gnn_results.get('pearson_r', 0):<15.4f}")
    print(f"{'Test Loss':<20} | {baseline_results.get('test_loss', 0):<15.6f} | {gnn_results.get('test_loss', 0):<15.6f}")
    print(f"{'Val Loss':<20} | {baseline_results.get('val_loss', 0):<15.6f} | {gnn_results.get('val_loss', 0):<15.6f}")
    print("==================================================")


if __name__ == "__main__":
    main()
