#!/bin/bash
# Extend Model A (300 features) and Model A with Dayhoff groups (97 features) from 5 to 10 seeds
# (runs only the new seeds 5-9), then print the 10-seed paired comparison.
# A dataset whose seeds 5-9 result already exists is SKIPPED (so a second call never re-runs finished work).
# Run with:  conda activate dl_model_env ;  caffeinate -i bash run_a_10seeds.sh
cd "$(dirname "$0")"
mkdir -p logs
for name in model_a model_a_dayhoff; do
    if [ -e "results/${name}_seeds5-9_fair.json" ]; then echo "$name seeds 5-9 already done - skipped"; continue; fi
    python run_fair.py "$name" --config model2 --seeds 5,6,7,8,9 > "logs/${name}_seeds5-9.log" 2>&1 \
        && echo "$name seeds 5-9 done" || echo "$name FAILED (see logs/${name}_seeds5-9.log)"
done
python compare_10seeds.py model_a model_a_dayhoff
