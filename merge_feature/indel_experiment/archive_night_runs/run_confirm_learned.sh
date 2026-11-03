#!/bin/bash
# Confirm E-LearnedSoP (Model E with ONE learned-SoP feature instead of the 231 pairs):
#  1. Model 2: seeds 5-9 added for Model D, Model E and E-LearnedSoP -> 10 paired seeds
#  2. Model 1: Model D, Model E, E-LearnedSoP on 5 seeds
#  3. Random Forest: Model E and E-LearnedSoP on 3 seeds (Model D RF exists)
# Mac only, one training at a time, resumable (finished seeds are skipped).
cd "$(dirname "$0")/.."
mkdir -p logs
while pgrep -f "run_optuna.py|run_tuned.py|run_history.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') quick tests (Model 1 path + RF path) ==="
python run_history.py model_e_learned --config model1 --quick > logs/confirm_quick_m1.log 2>&1 && grep -- "->" logs/confirm_quick_m1.log || { echo "!! Model 1 quick test failed"; tail -8 logs/confirm_quick_m1.log; }
python run_rf.py model_e_learned --quick > logs/confirm_quick_rf.log 2>&1 && grep -- "->" logs/confirm_quick_rf.log || { echo "!! RF quick test failed"; tail -8 logs/confirm_quick_rf.log; }
echo "=== $(date '+%H:%M') 1. Model 2, seeds 5-9 ==="
for N in model_d model_d_subst2pairs model_e_learned; do
  python run_history.py $N --seeds 5,6,7,8,9 >> "logs/${N}_hist.log" 2>&1 || echo "!! $N failed"
  echo "$(date '+%H:%M') $N done"; grep -- "->" "logs/${N}_hist.log" | tail -5
done
python compare_variants.py
python paper_metrics.py --compare model_d_hist model_e_learned_hist
python paper_metrics.py --compare model_d_subst2pairs_hist model_e_learned_hist | head -4
echo "=== $(date '+%H:%M') 2. Model 1, 5 seeds ==="
for N in model_d model_d_subst2pairs model_e_learned; do
  python run_history.py $N --config model1 --seeds 12345,1,2,3,4 >> "logs/${N}_model1_hist.log" 2>&1 || echo "!! $N model1 failed"
  echo "$(date '+%H:%M') $N model1 done"
done
python compare_variants.py --config model1
python paper_metrics.py --compare model_d_model1_hist model_e_learned_model1_hist
echo "=== $(date '+%H:%M') 3. Random Forest, 3 seeds ==="
for N in model_e model_e_learned; do
  python run_rf.py $N --seeds 12345,1,2 >> "logs/${N}_rf.log" 2>&1 || echo "!! RF $N failed"
  grep -- "->" "logs/${N}_rf.log" | tail -3
done
python summarize_rf.py
python paper_metrics.py --compare model_d_rf model_e_learned_rf
echo "=== $(date '+%H:%M') all done ==="
