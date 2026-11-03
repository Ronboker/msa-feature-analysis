#!/bin/bash
# Learning curve: Model D and Model A (Model 2, default settings) on 25/50/75% of the training families,
# 3 seeds each (100% = the earlier run_history.py runs). Mac only, one training at a time, resumable.
cd "$(dirname "$0")"
mkdir -p logs
while pgrep -f "run_optuna.py|run_tuned.py|run_history.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') quick test ==="
if ! python run_history.py model_d --frac 0.5 --quick > logs/learning_curve_quick_test.log 2>&1; then
  echo "!! quick test failed - see logs/learning_curve_quick_test.log"; tail -15 logs/learning_curve_quick_test.log; exit 1
fi
grep -- "->" logs/learning_curve_quick_test.log
for FRAC in 0.25 0.5 0.75; do
  for NAME in model_d model_a; do
    echo "=== $(date '+%H:%M') $NAME on $FRAC of the training families ==="
    python run_history.py "$NAME" --frac $FRAC --seeds 12345,1,2 >> "logs/${NAME}_learning_curve.log" 2>&1 || echo "!! failed"
    grep -- "->" "logs/${NAME}_learning_curve.log" | tail -3
  done
done
echo "=== $(date '+%H:%M') learning curve ==="
python learning_curve.py
echo "=== $(date '+%H:%M') all done ==="
