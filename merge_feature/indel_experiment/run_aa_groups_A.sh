#!/bin/bash
# Model A with the 231 pair counts replaced by amino-acid group counts, vs full Model A.
# Same seeds + family split as the earlier fair runs (Model 2 config, 5 seeds).
# Run with:  conda activate dl_model_env ;  caffeinate -i bash run_aa_groups_A.sh
cd "$(dirname "$0")"
mkdir -p logs
for name in model_a_hp model_a_dayhoff; do
    python run_fair.py "$name" --config model2 --n 5 > "logs/$name.log" 2>&1 \
        && echo "$name done" || echo "$name FAILED (see logs/$name.log)"
done
python compare_clustered_A.py
