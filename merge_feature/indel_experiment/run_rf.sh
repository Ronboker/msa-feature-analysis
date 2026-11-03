#!/bin/bash
# Check 2 (Ksenia): Random Forest on all 6 sets, 3 seeds. Runs LAST: waits for Optuna and the overfitting checks.
cd "$(dirname "$0")"
mkdir -p logs
while pgrep -f "run_optuna.py|run_tuned.py|run_history.py|run_fair.py|run_replace_all_10seeds" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') quick test (20 trees) ==="
if ! python run_rf.py model_d --quick > logs/rf_quick_test.log 2>&1; then
  echo "!! quick test failed - see logs/rf_quick_test.log"; tail -15 logs/rf_quick_test.log; exit 1
fi
grep -- "->" logs/rf_quick_test.log
for NAME in model_d model_a baseline_only merged_features model_b model_c; do
  echo "=== $(date '+%H:%M') RF $NAME ==="
  python run_rf.py "$NAME" --seeds 12345,1,2 >> "logs/${NAME}_rf.log" 2>&1 || echo "!! RF $NAME failed"
  grep -- "->" "logs/${NAME}_rf.log" | tail -3
done
echo "=== $(date '+%H:%M') summary ==="
python summarize_rf.py
python paper_metrics.py --compare model_d_rf model_a_rf
python paper_metrics.py --compare model_d_rf model_c_rf
echo "=== $(date '+%H:%M') all done ==="
