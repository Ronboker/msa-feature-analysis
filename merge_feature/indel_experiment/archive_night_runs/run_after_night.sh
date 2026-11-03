#!/bin/bash
# Cheap post-processing (no training): waits for run_confirm_learned.sh and run_learned231.sh,
# then recomputes the paper metrics (per-batch files) and runs the family bootstrap on all 10 seeds.
cd "$(dirname "$0")/.."
mkdir -p logs
while pgrep -f "run_confirm_learned|run_learned231|run_history.py|run_rf.py|run_fair.py" > /dev/null; do
  echo "$(date '+%H:%M') night runs still going - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') paper metrics (all runs) ==="
python paper_metrics.py > logs/paper_metrics_after_night.log 2>&1 || echo "!! paper_metrics failed"
echo "=== $(date '+%H:%M') family bootstrap ==="
for P in "model_d_hist model_e_learned_hist" "model_d_hist model_d_subst2pairs_hist" \
         "model_d_subst2pairs_hist model_e_learned_hist" "model_e_learned_hist model_e_learned231_hist" \
         "model_d_model1_hist model_e_learned_model1_hist" "model_d_rf model_e_learned_rf"; do
  python family_bootstrap.py $P || echo "!! bootstrap $P failed"
done
echo "=== $(date '+%H:%M') all done ==="
