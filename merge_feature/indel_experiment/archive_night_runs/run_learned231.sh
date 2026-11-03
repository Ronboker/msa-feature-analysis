#!/bin/bash
# E-LearnedSoP231: the learned-SoP feature built from ALL 231 pairs (incl. the 21 gap pairs), 5 seeds,
# to compare with E-LearnedSoP (210 amino-acid pairs only). Waits for run_confirm_learned.sh to finish.
cd "$(dirname "$0")/.."
mkdir -p logs
while pgrep -f "run_confirm_learned|run_optuna.py|run_tuned.py|run_history.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') quick test ==="
if ! python run_history.py model_e_learned231 --quick > logs/model_e_learned231_quick_test.log 2>&1; then
  echo "!! quick test failed"; tail -10 logs/model_e_learned231_quick_test.log; exit 1
fi
grep -- "->" logs/model_e_learned231_quick_test.log
echo "=== $(date '+%H:%M') E-LearnedSoP231 (5 seeds) ==="
python run_history.py model_e_learned231 --seeds 12345,1,2,3,4 >> logs/model_e_learned231_hist.log 2>&1 || echo "!! failed"
grep -- "->" logs/model_e_learned231_hist.log | tail -5
python compare_variants.py
python paper_metrics.py --compare model_d_hist model_e_learned231_hist
python paper_metrics.py --compare model_e_learned_hist model_e_learned231_hist | head -4
echo "=== $(date '+%H:%M') all done ==="
