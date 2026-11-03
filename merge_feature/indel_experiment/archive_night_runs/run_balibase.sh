#!/bin/bash
# BAliBASE (empirical, 294 families), trained SEPARATELY as in the paper. Main question: can Model E (Ron's 231 pairs
# instead of the 12 pure-substitution SoP) replace Model D on REAL data?
#  1. Model 2, Model D vs Model E, 10 paired seeds  (~20 trainings)
#  2. paper metrics + family bootstrap (D vs E)
#  3. within-aligner Model 2 (Step A), D and E, 5 seeds + two-part pick
# Mac only, one training at a time (waits for other trainings), resumable. Run with:  bash run_balibase.sh
cd "$(dirname "$0")/.."
mkdir -p logs
while pgrep -f "run_history.py|run_optuna.py|run_tuned.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') quick tests ==="
for N in balibase_d balibase_e; do
  python run_history.py $N --quick > logs/${N}_quick_test.log 2>&1 && grep -- "->" logs/${N}_quick_test.log \
    || { echo "!! $N quick test failed"; tail -15 logs/${N}_quick_test.log; exit 1; }
done
echo "=== $(date '+%H:%M') 1. Model 2, D and E, 10 seeds ==="
for N in balibase_d balibase_e; do
  python run_history.py $N --seeds 12345,1,2,3,4,5,6,7,8,9 >> logs/${N}_hist.log 2>&1 || echo "!! $N failed"
  echo "$(date '+%H:%M') $N done"; grep -- "->" logs/${N}_hist.log | tail -10
done
echo "=== $(date '+%H:%M') 2. paper metrics + bootstrap ==="
python paper_metrics.py > logs/paper_metrics_balibase.log 2>&1 || echo "!! paper_metrics failed"
python paper_metrics.py --compare balibase_d_hist balibase_e_hist
python family_bootstrap.py balibase_d_hist balibase_e_hist || echo "!! bootstrap failed"
echo "=== $(date '+%H:%M') 3. within-aligner, D and E, 5 seeds ==="
for N in balibase_d balibase_e; do
  python run_history.py $N --within-aligner --seeds 12345,1,2,3,4 >> logs/${N}_wa_hist.log 2>&1 || echo "!! $N wa failed"
  echo "$(date '+%H:%M') $N wa done"
done
python within_aligner_compare.py balibase_d_hist balibase_d_wa_hist
python within_aligner_compare.py balibase_d_wa_hist balibase_e_wa_hist
python two_part_pick.py balibase_d_hist balibase_d_wa_hist balibase_e_hist balibase_e_wa_hist
echo "=== $(date '+%H:%M') all done ==="
