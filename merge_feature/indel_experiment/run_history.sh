#!/bin/bash
# Overfitting check (train vs validation vs test) for the replacement models.
# Runs ONE training at a time, on the Mac only (no server). Resumable: finished seeds are skipped.
# Waits if another training (run_fair.py / run_replace_all_10seeds.sh) is still running.
cd "$(dirname "$0")"
mkdir -p logs
while pgrep -f "run_fair.py|run_replace_all_10seeds" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
for NAME in model_d model_a model_d_subst2pairs model_d_unw2pairs model_a_dayhoff; do
  echo "=== $(date '+%H:%M') $NAME ==="
  python run_history.py "$NAME" --seeds 12345,1,2 >> "logs/${NAME}_hist.log" 2>&1 || echo "!! $NAME failed - see logs/${NAME}_hist.log"
  grep -- "->" "logs/${NAME}_hist.log" | tail -3
done
echo "=== $(date '+%H:%M') all done ==="
python analyze_history.py
