"""
Full pipeline: feature extraction → merge → prediction.

Run with sp_env (which has ete3 and bio tools):
    conda run -n sp_env python main.py [FAMILY_ID]

FAMILY_ID is optional. If provided, runs only that family subdirectory:
    conda run -n sp_env python main.py 23410
    conda run -n sp_env python main.py 348262
If omitted, runs on the full alternative_msas_test directory.
"""
import sys
import os
import subprocess
import pandas as pd
from pathlib import Path

# Must run from a subdirectory so '../input_config_files/' resolves correctly.
# We change into 'tests/' and adjust paths accordingly.
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT / "tests")
sys.path.insert(0, str(PROJECT_ROOT))

from classes.config import Configuration
from classes.evo_model import EvoModel
from enums import SopCalcTypes, WeightMethods, StatsOutput
from multi_msa_service import multiple_msa_calc_features_and_labels

# ── Config ────────────────────────────────────────────────────────────────────

FAMILY_ID = sys.argv[1] if len(sys.argv) > 1 else None

if FAMILY_ID:
    MSA_BATCH_DIR = f"example_data/msas_{FAMILY_ID}"
    RUN_ID        = FAMILY_ID
else:
    MSA_BATCH_DIR = "example_data/alternative_msas_test"
    RUN_ID        = "all"

OUTPUT_DIR      = PROJECT_ROOT / "output"
FEATURES_CSV    = PROJECT_ROOT / "example_data" / "features" / f"computed_features_{RUN_ID}.csv"
PREDICTIONS_DIR = PROJECT_ROOT / "example_data" / "predictions"

MODEL_PATH  = PROJECT_ROOT / "dl_model/input/orthomam_model2/regressor_model_0_mode1_dseq_from_true.keras"
SCALER_PATH = PROJECT_ROOT / "dl_model/input/orthomam_model2/scaler_0_mode1_dseq_from_true.pkl"
PREDICT_SCRIPT = PROJECT_ROOT / "dl_model/scripts/predict_pretrained_main.py"

# ── Step 1: Feature extraction ────────────────────────────────────────────────

def run_feature_extraction():
    OUTPUT_DIR.mkdir(exist_ok=True)
    configuration = Configuration(
        models_list=[
            EvoModel(-10, -0.5, 'BLOSUM62'), EvoModel(-6, -0.5, 'BLOSUM62'),
            EvoModel(-10, -1,   'BLOSUM62'), EvoModel(-6, -1,   'BLOSUM62'),
            EvoModel(-10, -0.2, 'BLOSUM62'), EvoModel(-6, -0.2, 'BLOSUM62'),
            EvoModel(-10, -0.5, 'PAM250'),   EvoModel(-6, -0.5, 'PAM250'),
            EvoModel(-10, -1,   'PAM250'),   EvoModel(-6, -1,   'PAM250'),
            EvoModel(-10, -0.2, 'PAM250'),   EvoModel(-6, -0.2, 'PAM250'),
        ],
        sop_clac_type=SopCalcTypes.EFFICIENT,
        input_files_dir_name=MSA_BATCH_DIR,
        additional_weights={
            WeightMethods.HENIKOFF_WG,
            WeightMethods.HENIKOFF_WOG,
            WeightMethods.CLUSTAL_MID_ROOT,
            WeightMethods.CLUSTAL_DIFFERENTIAL_SUM,
        },
        k_values=[5, 10, 20],
        stats_output={StatsOutput.ALL},
    )
    print("Step 1: extracting features...")
    multiple_msa_calc_features_and_labels(configuration)
    print(f"  done → {OUTPUT_DIR}")

# ── Step 2: Merge output CSVs into one features file ─────────────────────────

def merge_features():
    print("Step 2: merging feature files...")
    dfs = {}
    for csv_file in sorted(OUTPUT_DIR.glob("*.csv")):
        df = pd.read_csv(csv_file)
        # use 'code' as join key; drop it from non-first files to avoid duplication
        dfs[csv_file.stem] = df

    if not dfs:
        raise RuntimeError(f"No CSV files found in {OUTPUT_DIR}")

    merged = None
    for name, df in dfs.items():
        # normalize: some CSVs use code_<suffix> instead of code
        if "code" not in df.columns:
            alt = [c for c in df.columns if c.startswith("code_")]
            if alt:
                df = df.rename(columns={alt[0]: "code"})

        if merged is None:
            merged = df
        else:
            # join on 'code', keeping all columns (drop duplicate 'code' from right)
            on_cols = [c for c in df.columns if c in merged.columns and c != "code"]
            right = df.drop(columns=on_cols, errors="ignore")
            merged = merged.merge(right, on="code", how="inner")

    # add code1 (batch id) and drop all-NaN columns
    batch_id = Path(MSA_BATCH_DIR).parts[-1] if "/" not in MSA_BATCH_DIR else MSA_BATCH_DIR.split("/")[-1]
    merged["code1"] = RUN_ID
    merged = merged.dropna(axis=1, how="all")

    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(FEATURES_CSV, index=False)
    print(f"  done → {FEATURES_CSV}  ({len(merged)} rows, {len(merged.columns)} columns)")

# ── Step 3: Run prediction model ──────────────────────────────────────────────

def run_prediction(shap: bool = False, shap_sample_n: int = 500):
    print("Step 3: running prediction model...")
    PREDICTIONS_DIR.mkdir(exist_ok=True)
    cmd = [
        "conda", "run", "-n", "dl_model_env", "python", str(PREDICT_SCRIPT),
        "--features-file",       str(FEATURES_CSV),
        "--true-score-name",     "dseq_from_true",
        "--scaler-type-features","rank",
        "--scaler-type-labels",  "rank",
        "--model-path",          str(MODEL_PATH),
        "--scaler-path",         str(SCALER_PATH),
        "--out-dir",             str(PREDICTIONS_DIR),
        "--run-id",              RUN_ID,
    ]
    if shap:
        cmd += ["--shap", "--shap-sample-n", str(shap_sample_n)]
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT / "dl_model" / "scripts"))
    if result.returncode != 0:
        raise RuntimeError("Prediction script failed.")
    print(f"  done → {PREDICTIONS_DIR}")

# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_feature_extraction()
    merge_features()
    run_prediction(shap=True, shap_sample_n=500)
