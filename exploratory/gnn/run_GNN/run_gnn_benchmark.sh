#!/bin/bash
# Full GNN benchmark on LAB2's dl_model, one command:
#   1. check the MSA folder covers every family           (check_msa_dir.py)
#   2. extract the GNN features for all families          (build_gnn_features.py, resumable)
#   3. Merged and Merged + GNN, Model 2 and Model 1 x 5 seeds, same families per seed (run_fair.py)
#      Merged is re-run here so both sides use the same LAB2 code.
#   4. tables, graphs and paired tests                    (analyze_fair.py, paired_tests.py)
# Usage: ./run_gnn_benchmark.sh /path/to/alternative_msas [workers]
set -e
MSA_DIR="$1"; WORKERS="${2:-4}"
[ -z "$MSA_DIR" ] && { echo "usage: $0 /path/to/alternative_msas [workers]"; exit 1; }
cd "$(dirname "$0")"
mkdir -p logs

python check_msa_dir.py --msa-dir "$MSA_DIR" || { echo "MSA folder incomplete - see msa_dir_missing.csv"; exit 1; }
python build_gnn_features.py --msa-dir "$MSA_DIR" --workers "$WORKERS" | tee logs/build_gnn_features.log

for name in merged_features merged_gnn; do
    python run_fair.py "$name" --config model2 --n 5 > "logs/$name.log" 2>&1 && echo "$name Model 2 done"
    python run_fair.py "$name" --config model1 --n 5 > "logs/${name}_model1.log" 2>&1 && echo "$name Model 1 done"
done
python analyze_fair.py > logs/analyze_final.log 2>&1
python paired_tests.py > logs/paired_tests.log 2>&1
grep -A4 "Merged + GNN vs Merged" logs/paired_tests.log || true
echo "ALL DONE - results in LAB2/run_GNN/results/"
