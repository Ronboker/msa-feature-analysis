#!/bin/bash
# Model A reduced by clusters (126 features) vs full Model A (300 features).
# Same seeds + same family split as the earlier fair runs, so the results are directly comparable
# to results/model_a_fair.json. Model 2 config (ranking). ~10 runs.
cd "$(dirname "$0")"
mkdir -p logs
for name in model_a_rep model_a_mean; do
    python run_fair.py "$name" --config model2 --n 5 > "logs/$name.log" 2>&1 \
        && echo "$name done" || echo "$name FAILED (see logs/$name.log)"
done
python compare_clustered_A.py
