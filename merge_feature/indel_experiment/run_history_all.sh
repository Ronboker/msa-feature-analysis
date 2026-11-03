#!/bin/bash
# Overfitting check for ALL sets (OrthoMaM, Merged, Model A-D) in BOTH configs (Model 1, Model 2), 3 seeds.
# Model 2 runs of Model A / Model D already exist (skipped automatically). Mac only, one training at a time.
# Waits until Optuna (run_optuna.sh, incl. the tuned 10-seed runs) and any other training have finished.
cd "$(dirname "$0")"
mkdir -p logs
while pgrep -f "run_optuna|run_tuned|run_fair.py|run_replace_all_10seeds|run_history.py" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') quick test of the Model 1 path ==="
if ! python run_history.py model_d --config model1 --quick > logs/history_model1_quick_test.log 2>&1; then
  echo "!! quick test failed - see logs/history_model1_quick_test.log"; tail -15 logs/history_model1_quick_test.log; exit 1
fi
grep -- "->" logs/history_model1_quick_test.log
for CONFIG in model2 model1; do
  for NAME in baseline_only merged_features model_a model_b model_c model_d; do
    echo "=== $(date '+%H:%M') $NAME [$CONFIG] ==="
    python run_history.py "$NAME" --config $CONFIG --seeds 12345,1,2 >> "logs/${NAME}_${CONFIG}_hist.log" 2>&1 || echo "!! $NAME $CONFIG failed"
    grep -- "->" "logs/${NAME}_${CONFIG}_hist.log" | tail -3
  done
done
# overfitting again with the Optuna settings: did tuning shrink the train-validation gap?
for NAME in model_d model_a model_d_subst2pairs; do
  if [ -f "results/optuna/${NAME}_best.json" ]; then
    echo "=== $(date '+%H:%M') $NAME [model2, Optuna settings] ==="
    python run_history.py "$NAME" --tuned --seeds 12345,1,2 >> "logs/${NAME}_tuned_hist.log" 2>&1 || echo "!! $NAME tuned failed"
    grep -- "->" "logs/${NAME}_tuned_hist.log" | tail -3
  fi
done
echo "=== $(date '+%H:%M') all done ==="
python analyze_history.py
