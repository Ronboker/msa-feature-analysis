#!/bin/bash
# Extend Model D and Model D + hydrophobic/polar from 5 to 10 seeds (runs only the new seeds 5-9),
# then print the 10-seed paired comparison.
# Run with:  conda activate dl_model_env ;  caffeinate -i bash run_d_10seeds.sh
cd "$(dirname "$0")"
mkdir -p logs
for name in model_d model_d_hp; do
    python run_fair.py "$name" --config model2 --seeds 5,6,7,8,9 > "logs/${name}_seeds5-9.log" 2>&1 \
        && echo "$name seeds 5-9 done" || echo "$name FAILED (see logs/${name}_seeds5-9.log)"
done
python compare_d_10seeds.py
