#!/bin/bash
# Fair comparison: every dataset x 5 seeds on the same families (split_by_family_id),
# then pick best MSA vs SoP over all seeds. Outputs stay in indel_experiment/.
# Logs: logs/<name>.log
cd "$(dirname "$0")"
mkdir -p logs

for name in merged_features baseline_only model_a model_b model_c; do
    python run_fair.py "$name" --n 5 > "logs/$name.log" 2>&1 \
        && echo "$name done" || echo "$name FAILED (see logs/$name.log)"
done
python pick_best_vs_sop.py > logs/pick_best.log 2>&1 && echo "pick best done" || echo "pick best FAILED"
echo ALL DONE
