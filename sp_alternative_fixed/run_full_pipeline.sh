#!/bin/bash
# Full pipeline: MSA generation → recovery → feature extraction → prediction.
# Run from the project root:
#   bash run_full_pipeline.sh

set -e
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

echo "=========================================="
echo "STEP 1: Generate alternative MSAs"
echo "=========================================="
bash run_msa_pipeline.sh

echo ""
echo "=========================================="
echo "STEP 2: Recover any missing MSAs"
echo "=========================================="
bash recover_msas.sh

echo ""
echo "=========================================="
echo "STEP 3: Feature extraction + prediction"
echo "=========================================="
conda run -n sp_env python main.py

echo ""
echo "=========================================="
echo "All done! Results in example_data/predictions/"
echo "=========================================="
