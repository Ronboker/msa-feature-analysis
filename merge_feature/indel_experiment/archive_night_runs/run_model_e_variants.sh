#!/bin/bash
# Ways to reduce Model E's overfitting - each one is its own model (see VARIANTS in run_history.py):
#   model_e_dayhoff  28 Dayhoff group pairs instead of 231 pairs
#   model_e_210      only the 210 amino-acid pairs (no gap pairs)
#   model_e_learned  one learned-SoP feature (Ridge on the 210 aa pairs, fitted on training families only)
#   model_e_lasso    only the pairs a Lasso keeps (fitted on training families only)
#   model_e_l1input  all features + extra L1 (Lasso) on the input layer of the network
#   Optuna with 3-split tuning for Model E (fixes the unstable single-split tuning)
# Each: overfitting check (train / validation / test) on 5 seeds. Mac only, one training at a time, resumable.
cd "$(dirname "$0")/.."
mkdir -p logs
while pgrep -f "run_optuna.py|run_tuned.py|run_history.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
SEEDS=12345,1,2,3,4
OK=""
for V in model_e_dayhoff model_e_210 model_e_learned model_e_lasso model_e_l1input; do
  echo "=== $(date '+%H:%M') quick test $V ==="
  if python run_history.py "$V" --quick > "logs/${V}_quick_test.log" 2>&1; then
    grep -- "->" "logs/${V}_quick_test.log"; OK="$OK $V"
  else
    echo "!! quick test $V failed - skipped (see logs/${V}_quick_test.log)"; tail -5 "logs/${V}_quick_test.log"
  fi
done
echo "=== $(date '+%H:%M') baselines: Model D and Model E on 5 seeds ==="
python run_history.py model_d --seeds $SEEDS >> logs/model_d_hist.log 2>&1 || echo "!! model_d failed"
python run_history.py model_d_subst2pairs --seeds $SEEDS >> logs/model_d_subst2pairs_hist.log 2>&1 || echo "!! model E failed"
for V in $OK; do
  echo "=== $(date '+%H:%M') $V (5 seeds) ==="
  python run_history.py "$V" --seeds $SEEDS >> "logs/${V}_hist.log" 2>&1 || echo "!! $V failed"
  grep -- "->" "logs/${V}_hist.log" | tail -5
done
echo "=== $(date '+%H:%M') interim summary ==="
python compare_variants.py
# Optuna with 3-split tuning for Model E (15 trials x 3 splits), a fresh process every 2 trials
complete() { python - "$1" <<'P'
import sys, optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
try:
    from optuna.storages.journal import JournalFileBackend as B
except ImportError:
    from optuna.storages import JournalFileStorage as B
s = optuna.load_study(study_name=sys.argv[1], storage=optuna.storages.JournalStorage(B(f"results/optuna/{sys.argv[1]}.journal")))
print(sum(t.state == optuna.trial.TrialState.COMPLETE for t in s.trials))
P
}
for i in $(seq 1 15); do
  N=$(complete model_d_subst2pairs_cv 2>/dev/null || echo 0)
  echo "=== $(date '+%H:%M') Optuna (3 splits) Model E: $N/15 trials done ==="
  if [ "$N" -ge 15 ] && [ -f results/optuna/model_d_subst2pairs_cv_best.json ]; then break; fi
  python run_optuna.py model_d_subst2pairs --cv --trials 15 --max-new 2 >> logs/model_e_optuna_cv.log 2>&1 || echo "!! optuna process error (retrying)"
done
tail -3 logs/model_e_optuna_cv.log
if [ -f results/optuna/model_d_subst2pairs_cv_best.json ]; then
  echo "=== $(date '+%H:%M') Model E with 3-split Optuna settings (5 seeds) ==="
  python run_history.py model_d_subst2pairs --hp-file results/optuna/model_d_subst2pairs_cv_best.json --seeds $SEEDS >> logs/model_e_tunedcv_hist.log 2>&1 || echo "!! tunedcv failed"
  grep -- "->" logs/model_e_tunedcv_hist.log | tail -5
fi
echo "=== $(date '+%H:%M') final summary ==="
python compare_variants.py
python paper_metrics.py --compare model_d_hist model_d_subst2pairs_hist
for V in $OK model_d_subst2pairs_tunedcv; do
  [ -f "results/${V}_hist.json" ] && python paper_metrics.py --compare model_d_hist "${V}_hist" | head -4
done
echo "=== $(date '+%H:%M') all done ==="
