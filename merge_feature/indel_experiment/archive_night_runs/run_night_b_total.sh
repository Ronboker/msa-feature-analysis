#!/bin/bash
# Test 1 (31 Oct): does Model B use WHICH residue faces a gap?  B vs B_total (20 residue-gap counts merged into one total).
# Prediction: empirical (BAliBASE) B_total worse than B; simulated (OrthoMaM, INDELible ignores residue type) about equal.
# Model 2, 10 paired seeds, one training at a time. Run with:  nohup bash run_night_b_total.sh > logs/run_night_b_total.log 2>&1 &
cd "$(dirname "$0")/.."; mkdir -p logs
PY=/opt/homebrew/Caskroom/miniforge/base/envs/dl_model_env/bin/python
S10=12345,1,2,3,4,5,6,7,8,9                       # run_history.py skips seeds that are already done
while pgrep -f "run_history.py" > /dev/null; do echo "$(date '+%a %H:%M') another training is running - waiting 10 min"; sleep 600; done
echo "=== $(date '+%a %H:%M') training ==="
for DS in balibase_b_total model_b model_b_total; do      # model_b: only seeds 3-9 are missing
  if "$PY" run_history.py $DS --quick > logs/nbt_${DS}_quick.log 2>&1; then
    "$PY" run_history.py $DS --seeds $S10 >> logs/nbt_${DS}.log 2>&1 || echo "!! $DS failed"
    echo "$(date '+%H:%M') $DS done"
  else echo "!! quick test $DS failed"; tail -12 logs/nbt_${DS}_quick.log; fi
done
echo "=== $(date '+%a %H:%M') per-batch metrics, then comparisons ==="
"$PY" paper_metrics.py > logs/nbt_paper_metrics.log 2>&1      # writes per_batch files that the bootstrap needs
for P in "balibase_b_hist balibase_b_total_hist" "model_b_hist model_b_total_hist"; do
  echo "--- $P ---"; "$PY" family_bootstrap.py $P; "$PY" within_aligner_compare.py $P
done
echo "=== $(date '+%a %H:%M') all done ==="
