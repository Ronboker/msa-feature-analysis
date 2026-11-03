#!/bin/bash
# Night 24->25 Oct 2026 (start 21:00). Four checks, ONE training at a time. Main comparison everywhere: Model D vs Model E.
#  0. build the BAliBASE + consistency tables (no training, minutes)
#  1. OrthoMaM + consistency: model_d_cons vs model_e_cons, Model 2 10 seeds + within-aligner 5 seeds + two-part pick
#  (check 4, learned gap penalty, runs the next night: run_night_26oct.sh)
#  3. BAliBASE + consistency: balibase_d_cons vs balibase_e_cons, 10 seeds
#  2. normalized pairs: model_e_pairnorm, Model 1 5 seeds + Model 2 5 seeds
# A failed quick test skips only that check (the others still run). Resumable. Run with:  bash run_night_25oct.sh
cd "$(dirname "$0")/.."
mkdir -p logs
S5=12345,1,2,3,4; S10=12345,1,2,3,4,5,6,7,8,9
wait_free() { while pgrep -f "run_history.py|run_optuna.py|run_tuned.py|run_fair.py|run_rf.py|run_balibase.sh" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300; done; }
quick() {  # quick <name> [flags...]  -> 0 if ok
  local n=$1; shift
  python run_history.py $n "$@" --quick > logs/${n}_night25_quick.log 2>&1 && grep -- "->" logs/${n}_night25_quick.log && return 0
  echo "!! quick test $n $* failed - skipping this check"; tail -12 logs/${n}_night25_quick.log; return 1
}
train() { local n=$1 seeds=$2; shift 2; python run_history.py $n --seeds $seeds "$@" >> logs/${n}$( [ "$*" ] && echo "_$(echo $* | tr -d ' -')" )_night25.log 2>&1 || echo "!! $n $* failed"; echo "$(date '+%H:%M') $n $* done"; }
wait_free

echo "=== $(date '+%H:%M') 0. build BAliBASE + consistency tables ==="
if [ ! -f ../../../csv/balibase/BAliBASE_Model_E_cons.csv ]; then
  (cd ../consistency && python build_consistency_csv.py --dataset balibase) || echo "!! BAliBASE cons build failed"
fi
[ -f ../../../csv/consistency/Model_E_cons.csv ] || echo "!! csv/consistency/Model_E_cons.csv missing - did consistency --all + build finish? (check 1 will be skipped)"

echo "=== $(date '+%H:%M') 1. OrthoMaM + consistency (D_cons vs E_cons) ==="
if [ -f ../../../csv/consistency/Model_E_cons.csv ] && quick model_d_cons && quick model_e_cons; then
  for N in model_d_cons model_e_cons; do train $N $S10; done
  python paper_metrics.py > logs/paper_metrics_night25a.log 2>&1
  echo "--- D vs D_cons (does consistency help?) ---";   python paper_metrics.py --compare model_d_hist model_d_cons_hist
  echo "--- E vs E_cons ---";                            python paper_metrics.py --compare model_d_subst2pairs_hist model_e_cons_hist
  echo "--- D_cons vs E_cons (main question) ---";       python paper_metrics.py --compare model_d_cons_hist model_e_cons_hist
  python family_bootstrap.py model_d_cons_hist model_e_cons_hist; python family_bootstrap.py model_d_hist model_d_cons_hist
  python within_aligner_compare.py model_d_hist model_d_cons_hist
  for N in model_d_cons model_e_cons; do train $N $S5 --within-aligner; done
  python within_aligner_compare.py model_d_wa_hist model_d_cons_wa_hist
  python within_aligner_compare.py model_d_cons_wa_hist model_e_cons_wa_hist
  python two_part_pick.py model_d_cons_hist model_d_cons_wa_hist model_e_cons_hist model_e_cons_wa_hist
fi

echo "=== $(date '+%H:%M') 3. BAliBASE + consistency ==="
if [ -f ../../../csv/balibase/BAliBASE_Model_E_cons.csv ] && quick balibase_d_cons; then
  for N in balibase_d_cons balibase_e_cons; do train $N $S10; done
  python paper_metrics.py > logs/paper_metrics_night25c.log 2>&1
  echo "--- BAliBASE D vs D_cons ---";        python paper_metrics.py --compare balibase_d_hist balibase_d_cons_hist
  echo "--- BAliBASE D_cons vs E_cons ---";   python paper_metrics.py --compare balibase_d_cons_hist balibase_e_cons_hist
  python within_aligner_compare.py balibase_d_hist balibase_d_cons_hist
fi

echo "=== $(date '+%H:%M') 2. normalized pairs (E-pairnorm), Model 1 + Model 2 ==="
if quick model_e_pairnorm --config model1; then
  train model_e_pairnorm $S5 --config model1
  train model_e_pairnorm $S5
  python paper_metrics.py > logs/paper_metrics_night25d.log 2>&1
  echo "--- Model 1: D vs E-pairnorm ---";  python paper_metrics.py --compare model_d_model1_hist model_e_pairnorm_model1_hist
  echo "--- Model 1: E vs E-pairnorm ---";  python paper_metrics.py --compare model_d_subst2pairs_model1_hist model_e_pairnorm_model1_hist
  echo "--- Model 2: D vs E-pairnorm ---";  python paper_metrics.py --compare model_d_hist model_e_pairnorm_hist
fi
python compare_variants.py > logs/compare_variants_night25.log 2>&1; python compare_variants.py --config model1 >> logs/compare_variants_night25.log 2>&1
echo "=== $(date '+%H:%M') all done ==="
