#!/bin/bash
# Model 1 (standard regression) on the same 5 datasets x 5 seeds, fair split.
# Waits for run_all_fair.sh (Model 2) to finish first so the two don't compete for CPU.
# Logs: logs/<name>_model1.log
cd "$(dirname "$0")"
mkdir -p logs

while pgrep -f run_all_fair.sh > /dev/null; do sleep 60; done

for name in merged_features baseline_only model_a model_b model_c; do
    python run_fair.py "$name" --config model1 --n 5 > "logs/${name}_model1.log" 2>&1 \
        && echo "$name model1 done" || echo "$name model1 FAILED (see logs/${name}_model1.log)"
done
echo ALL MODEL1 DONE
