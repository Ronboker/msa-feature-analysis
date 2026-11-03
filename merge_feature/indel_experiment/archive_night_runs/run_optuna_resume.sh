#!/bin/bash
# Resume Optuna for Model A and Model D-12+pairs (the first run was killed by the Mac for memory),
# a fresh python process every 4 trials. Then: 10 tuned seeds, overfitting with the tuned settings,
# comparisons, and finally the Random Forest check (run_rf.sh). Mac only, one training at a time.
cd "$(dirname "$0")/.."
mkdir -p logs
while pgrep -f "run_optuna.py|run_tuned|run_history|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
complete() { python - "$1" <<'P'
import sys, optuna
from pathlib import Path
optuna.logging.set_verbosity(optuna.logging.WARNING)
name = sys.argv[1]
try:
    from optuna.storages.journal import JournalFileBackend as B
except ImportError:
    from optuna.storages import JournalFileStorage as B
s = optuna.load_study(study_name=name, storage=optuna.storages.JournalStorage(B(f"results/optuna/{name}.journal")))
print(sum(t.state == optuna.trial.TrialState.COMPLETE for t in s.trials))
P
}
for NAME in model_a model_d_subst2pairs; do
  for i in $(seq 1 15); do
    N=$(complete "$NAME" 2>/dev/null || echo 0)
    echo "=== $(date '+%H:%M') Optuna $NAME: $N/25 trials done ==="
    if [ "$N" -ge 25 ] && [ -f "results/optuna/${NAME}_best.json" ]; then break; fi
    python run_optuna.py "$NAME" --trials 25 --max-new 4 >> "logs/${NAME}_optuna.log" 2>&1 || echo "!! optuna process ended with an error (will retry)"
    if [ "$N" -ge 25 ]; then break; fi
  done
  tail -3 "logs/${NAME}_optuna.log"
done
for NAME in model_a model_d_subst2pairs; do
  echo "=== $(date '+%H:%M') 10 seeds with tuned settings: $NAME ==="
  python run_tuned.py "$NAME" >> "logs/${NAME}_tuned.log" 2>&1 || echo "!! tuned $NAME failed"
  echo "=== $(date '+%H:%M') overfitting with tuned settings: $NAME ==="
  python run_history.py "$NAME" --tuned --seeds 12345,1,2 >> "logs/${NAME}_tuned_hist.log" 2>&1 || echo "!! tuned hist $NAME failed"
  grep -- "->" "logs/${NAME}_tuned_hist.log" | tail -3
done
echo "=== $(date '+%H:%M') comparisons ==="
python compare_10seeds.py model_d model_d_tuned
python compare_10seeds.py model_a model_a_tuned
python compare_10seeds.py model_d_tuned model_a_tuned
python compare_10seeds.py model_d_tuned model_d_subst2pairs_tuned
python paper_metrics.py --compare model_d_tuned model_a_tuned
python paper_metrics.py --compare model_d_tuned model_d_subst2pairs_tuned
python analyze_history.py
echo "=== $(date '+%H:%M') Optuna part done - starting Random Forest ==="
bash run_rf.sh
echo "=== $(date '+%H:%M') everything done ==="
