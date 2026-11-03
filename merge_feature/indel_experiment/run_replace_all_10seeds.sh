#!/bin/bash
# 10 seeds for ALL replacement experiments (adds seeds 5-9; seeds 1-4,12345 already exist). Skips finished ones.
#   conda activate dl_model_env ; caffeinate -i bash run_replace_all_10seeds.sh      (~25 trainings, ~5 h)
cd "$(dirname "$0")"; mkdir -p logs
for name in model_d_nosubst model_d_subst2pairs model_d_subst2dayhoff model_d_nounw model_d_unw2pairs; do
    if [ -e "results/${name}_seeds5-9_fair.json" ]; then echo "$name seeds 5-9 already done - skipped"; continue; fi
    python run_fair.py "$name" --config model2 --seeds 5,6,7,8,9 > "logs/${name}_seeds5-9.log" 2>&1 \
        && echo "$(date +%H:%M) $name seeds 5-9 done" || echo "$name FAILED (see logs/${name}_seeds5-9.log)"
done
echo; echo "===== 10-seed comparisons ====="
for name in model_d_nosubst model_d_subst2pairs model_d_subst2dayhoff; do echo; python compare_10seeds.py model_d "$name"; done
echo; python compare_10seeds.py model_d_subst2pairs model_d_unw2pairs     # effect of the 4 gap-only SoP (with pairs)
echo; python compare_10seeds.py model_d_nosubst model_d_nounw             # effect of the 4 gap-only SoP (no pairs)
