#!/bin/bash
# Full GNN benchmark, one command:
#   1. check the MSA folder covers every family       (check_msa_dir.py)
#   2. extract the GNN features for all families      (build_gnn_features.py, resumable)
#   3. Merged + GNN, Model 2 and Model 1 x 5 seeds    (run_fair.py, same families as all earlier runs)
#   4. tables, graphs and paired tests vs Merged      (analyze_fair.py, paired_tests.py)
# Usage: ./run_gnn_benchmark.sh /path/to/alternative_msas [workers]
set -e
MSA_DIR="$1"; WORKERS="${2:-4}"
[ -z "$MSA_DIR" ] && { echo "usage: $0 /path/to/alternative_msas [workers]"; exit 1; }
cd "$(dirname "$0")"
mkdir -p logs

python check_msa_dir.py --msa-dir "$MSA_DIR" || { echo "MSA folder incomplete - see msa_dir_missing.csv"; exit 1; }
python build_gnn_features.py --msa-dir "$MSA_DIR" --workers "$WORKERS" | tee logs/build_gnn_features.log

cd ../indel_experiment
python run_fair.py merged_gnn --config model2 --n 5 > logs/merged_gnn.log 2>&1 && echo "Model 2 done"
python run_fair.py merged_gnn --config model1 --n 5 > logs/merged_gnn_model1.log 2>&1 && echo "Model 1 done"
python analyze_fair.py > logs/analyze_final.log 2>&1
python paired_tests.py > logs/paired_tests.log 2>&1
grep -A3 "Merged + GNN vs Merged" logs/paired_tests.log || true
echo "ALL DONE - results in indel_experiment/results/"
