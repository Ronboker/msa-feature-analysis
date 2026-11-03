#!/bin/bash
# Night 30->31 Oct, part B (starts after run_night_31oct.sh): BAliBASE without SoP, with and without the 2 GUIDANCE columns.
# Model 2, 10 paired seeds, one training at a time.
#   balibase_c_gap21        = no SoP at all + 21 gap pairs (+ GUIDANCE)   -> vs D, vs B (do the 4 gap-only SoP matter?)
#   balibase_b_noguid       = 4 gap-only SoP + 21 gap pairs, no GUIDANCE  -> vs D_noguid
#   balibase_c_gap21_noguid = no SoP + 21 gap pairs, no GUIDANCE          -> vs D_noguid, vs B_noguid
# If the SoP are needed only when GUIDANCE is missing, the noguid sets will lose against D_noguid while the GUIDANCE sets do not.
# Run with:  nohup bash run_night_31oct_b.sh > logs/run_night_31oct_b.log 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs
PY=/opt/homebrew/Caskroom/miniforge/base/envs/dl_model_env/bin/python
S10=12345,1,2,3,4,5,6,7,8,9
while pgrep -f "run_night_31oct.sh|run_history.py" > /dev/null; do
  echo "$(date '+%a %H:%M') other runs still going - waiting 10 min"; sleep 600; done
echo "=== $(date '+%a %H:%M') BAliBASE without SoP: training ==="
for DS in balibase_c_gap21 balibase_b_noguid balibase_c_gap21_noguid; do
  if "$PY" run_history.py $DS --quick > logs/n31b_${DS}_quick.log 2>&1; then
    "$PY" run_history.py $DS --seeds $S10 >> logs/n31b_${DS}.log 2>&1 || echo "!! $DS failed"
    echo "$(date '+%H:%M') $DS done"
  else echo "!! quick test $DS failed"; tail -12 logs/n31b_${DS}_quick.log; fi
done
echo "=== $(date '+%a %H:%M') comparisons (family bootstrap, 2,000 resamples) ==="
for P in "balibase_d_hist balibase_b_hist" "balibase_d_hist balibase_c_gap21_hist" "balibase_b_hist balibase_c_gap21_hist" \
         "balibase_d_noguid_hist balibase_b_noguid_hist" "balibase_d_noguid_hist balibase_c_gap21_noguid_hist" \
         "balibase_b_noguid_hist balibase_c_gap21_noguid_hist"; do
  echo "--- $P ---"; "$PY" family_bootstrap.py $P
done
echo "--- within-aligner ranking (MAFFT / PRANK / Muscle / BAli-Phy) ---"
"$PY" within_aligner_compare.py balibase_d_hist balibase_c_gap21_hist
"$PY" within_aligner_compare.py balibase_d_noguid_hist balibase_c_gap21_noguid_hist
"$PY" within_aligner_compare.py balibase_d_noguid_hist balibase_b_noguid_hist
echo "=== $(date '+%a %H:%M') all done ==="
