#!/bin/bash
# Research question: can the pair features REPLACE the 12 pure-substitution SoP features (match/mismatch)?
# Compared with Model D (all SoP) on the same seeds/families. 5 seeds each (extend later with --seeds 5,...,9).
# Run with:  conda activate dl_model_env ;  caffeinate -i bash run_replace_sop.sh
cd "$(dirname "$0")"; mkdir -p logs
for name in model_d_nosubst model_d_subst2pairs model_d_subst2dayhoff; do
    if [ -e "results/${name}_fair.json" ]; then echo "$name already done - skipped"; continue; fi
    python run_fair.py "$name" --config model2 --n 5 > "logs/$name.log" 2>&1 \
        && echo "$name done" || echo "$name FAILED (see logs/$name.log)"
done
for name in model_d_nosubst model_d_subst2pairs model_d_subst2dayhoff; do
    echo; python compare_10seeds.py model_d "$name"
done
