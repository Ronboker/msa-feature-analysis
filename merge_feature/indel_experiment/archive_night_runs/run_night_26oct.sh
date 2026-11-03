#!/bin/bash
# Night 25->26 Oct 2026 (start 21:00). Check 4 only, ONE training at a time. Main comparison everywhere: Model D vs Model E.
#  4. learned gap penalty: model_e_learnedgap (E without the 4 gap-only SoP + 1 learned gap score), 10 seeds
#     (+ baseline model_d_unw2pairs = E without the 4 gap-only SoP, 3 -> 10 seeds)
# A failed quick test skips only that check (the others still run). Resumable. Run with:  bash run_night_26oct.sh
cd "$(dirname "$0")/.."
mkdir -p logs
S5=12345,1,2,3,4; S10=12345,1,2,3,4,5,6,7,8,9
wait_free() { while pgrep -f "run_history.py|run_optuna.py|run_tuned.py|run_fair.py|run_rf.py|run_balibase.sh|run_night_25oct.sh" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300; done; }
quick() {  # quick <name> [flags...]  -> 0 if ok
  local n=$1; shift
  python run_history.py $n "$@" --quick > logs/${n}_night25_quick.log 2>&1 && grep -- "->" logs/${n}_night25_quick.log && return 0
  echo "!! quick test $n $* failed - skipping this check"; tail -12 logs/${n}_night25_quick.log; return 1
}
train() { local n=$1 seeds=$2; shift 2; python run_history.py $n --seeds $seeds "$@" >> logs/${n}$( [ "$*" ] && echo "_$(echo $* | tr -d ' -')" )_night25.log 2>&1 || echo "!! $n $* failed"; echo "$(date '+%H:%M') $n $* done"; }
wait_free

echo "=== $(date '+%H:%M') 4. learned gap penalty (E - 4 gap SoP + 1 learned gap score) ==="
if quick model_e_learnedgap; then
  train model_d_unw2pairs $S10      # baseline "E without the 4 gap-only SoP" (has 3 seeds -> 10)
  train model_e_learnedgap $S10
  python paper_metrics.py > logs/paper_metrics_night25b.log 2>&1
  echo "--- E vs E-learnedgap ---";      python paper_metrics.py --compare model_d_subst2pairs_hist model_e_learnedgap_hist
  echo "--- D vs E-learnedgap ---";      python paper_metrics.py --compare model_d_hist model_e_learnedgap_hist
  echo "--- E-without-gap-SoP (model_d_unw2pairs) vs E-learnedgap ---"; python paper_metrics.py --compare model_d_unw2pairs_hist model_e_learnedgap_hist
fi

python compare_variants.py > logs/compare_variants_night26.log 2>&1
echo "=== $(date '+%H:%M') all done ==="
