#!/bin/bash
# Check 3 (Ksenia): Optuna for D, A and D-12+pairs, then 10 seeds with the tuned settings + comparisons.
# Mac only, one training at a time, resumable. Waits until run_history.sh / other trainings end.
cd "$(dirname "$0")/.."
mkdir -p logs
while pgrep -f "run_history|run_fair.py|run_replace_all_10seeds" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') quick test (2 trials x 2 epochs) ==="
if ! python run_optuna.py model_d --quick > logs/optuna_quick_test.log 2>&1; then
  echo "!! quick test failed - see logs/optuna_quick_test.log"; tail -15 logs/optuna_quick_test.log; exit 1
fi
tail -2 logs/optuna_quick_test.log
MODELS="model_d model_a model_d_subst2pairs"
for NAME in $MODELS; do
  echo "=== $(date '+%H:%M') Optuna $NAME ==="
  python run_optuna.py "$NAME" --trials 25 >> "logs/${NAME}_optuna.log" 2>&1 || echo "!! optuna $NAME failed"
  tail -3 "logs/${NAME}_optuna.log"
done
for NAME in $MODELS; do
  echo "=== $(date '+%H:%M') 10 seeds with tuned settings: $NAME ==="
  python run_tuned.py "$NAME" >> "logs/${NAME}_tuned.log" 2>&1 || echo "!! tuned $NAME failed"
done
echo "=== $(date '+%H:%M') comparisons ==="
python compare_10seeds.py model_d model_d_tuned             # did tuning change D?
python compare_10seeds.py model_a model_a_tuned             # did tuning help A?
python compare_10seeds.py model_d_tuned model_a_tuned       # tuned vs tuned: is A still below D?
python compare_10seeds.py model_d_tuned model_d_subst2pairs_tuned
python paper_metrics.py --compare model_d_tuned model_a_tuned
python paper_metrics.py --compare model_d_tuned model_d_subst2pairs_tuned
echo "=== $(date '+%H:%M') all done ==="
