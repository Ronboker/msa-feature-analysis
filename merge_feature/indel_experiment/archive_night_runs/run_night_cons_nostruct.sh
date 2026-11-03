#!/bin/bash
# 31 Oct night, part 2 (waits for run_night_b_total.sh): BAliBASE D + our consistency, WITHOUT the 2 structure scores.
# Question: can GUIDANCE-like consistency (no protein structure needed) replace the FoldMason structure scores?
# Compare with D_nostruct (no structure, no consistency) and with D (structure, no consistency). Model 2, 10 paired seeds.
# Run with:  nohup bash run_night_cons_nostruct.sh > logs/run_night_cons_nostruct.log 2>&1 &
cd "$(dirname "$0")/.."; mkdir -p logs
PY=/opt/homebrew/Caskroom/miniforge/base/envs/dl_model_env/bin/python
S10=12345,1,2,3,4,5,6,7,8,9
sleep 120
while pgrep -f "run_night_b_total.sh|run_history.py" > /dev/null; do echo "$(date '+%a %H:%M') other run still going - waiting 10 min"; sleep 600; done
echo "=== $(date '+%a %H:%M') training balibase_d_cons_nostruct ==="
DS=balibase_d_cons_nostruct
if "$PY" run_history.py $DS --quick > logs/ncn_${DS}_quick.log 2>&1; then
  "$PY" run_history.py $DS --seeds $S10 >> logs/ncn_${DS}.log 2>&1 || echo "!! $DS failed"
else echo "!! quick test failed"; tail -12 logs/ncn_${DS}_quick.log; fi
echo "=== $(date '+%a %H:%M') per-batch metrics, then comparisons ==="
"$PY" paper_metrics.py > logs/ncn_paper_metrics.log 2>&1
for P in "balibase_d_noguid_hist balibase_d_cons_nostruct_hist" "balibase_d_hist balibase_d_cons_nostruct_hist" "balibase_d_cons_hist balibase_d_cons_nostruct_hist"; do
  echo "--- $P ---"; "$PY" family_bootstrap.py $P; "$PY" within_aligner_compare.py $P
done
echo "=== $(date '+%a %H:%M') all done ==="
