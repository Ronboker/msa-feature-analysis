#!/bin/bash
# Extend the pure-substitution SoP replacement test from 5 to 10 seeds (only the new seeds 5-9;
# Model D already has 10). Skips anything already done. Then prints the 10-seed paired comparisons vs Model D.
# Run with:  conda activate dl_model_env ;  caffeinate -i bash run_replace_sop_10seeds.sh
cd "$(dirname "$0")"; mkdir -p logs
for name in model_d_nosubst model_d_subst2pairs model_d_subst2dayhoff; do
    if [ -e "results/${name}_seeds5-9_fair.json" ]; then echo "$name seeds 5-9 already done - skipped"; continue; fi
    python run_fair.py "$name" --config model2 --seeds 5,6,7,8,9 > "logs/${name}_seeds5-9.log" 2>&1 \
        && echo "$name seeds 5-9 done" || echo "$name FAILED (see logs/${name}_seeds5-9.log)"
done
for name in model_d_nosubst model_d_subst2pairs model_d_subst2dayhoff; do
    echo; python compare_10seeds.py model_d "$name"
done
