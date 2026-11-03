#!/bin/bash
# Step A (Ksenia, 23 Oct): Model 2 that ranks INSIDE one aligner (batch = family x aligner, rank-scaling per
# family x aligner, split still by family). Model D and Model E, 5 seeds (same seeds = same test families as
# the existing model_d_hist / model_d_subst2pairs_hist). Mac only, one training at a time, resumable.
# The night scripts (run_confirm_learned.sh, run_learned231.sh) see run_history.py running and wait for it.
cd "$(dirname "$0")"
mkdir -p logs
while pgrep -f "run_optuna.py|run_tuned.py|run_history.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') quick test ==="
if ! python run_history.py model_d --within-aligner --quick > logs/model_d_wa_quick_test.log 2>&1; then
  echo "!! quick test failed"; tail -15 logs/model_d_wa_quick_test.log; exit 1
fi
grep -- "->" logs/model_d_wa_quick_test.log
for N in model_d model_d_subst2pairs; do
  echo "=== $(date '+%H:%M') $N within-aligner, 5 seeds ==="
  python run_history.py $N --within-aligner --seeds 12345,1,2,3,4 >> "logs/${N}_wa_hist.log" 2>&1 || echo "!! $N failed"
  grep -- "->" "logs/${N}_wa_hist.log" | tail -5
done
echo "=== $(date '+%H:%M') comparisons ==="
python within_aligner_compare.py model_d_hist model_d_wa_hist
python within_aligner_compare.py model_d_subst2pairs_hist model_d_subst2pairs_wa_hist
python within_aligner_compare.py model_d_wa_hist model_d_subst2pairs_wa_hist
echo "=== $(date '+%H:%M') all done ==="
