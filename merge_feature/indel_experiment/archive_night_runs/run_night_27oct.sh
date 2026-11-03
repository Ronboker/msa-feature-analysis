#!/bin/bash
# Night 26->27 Oct 2026 (Mon, start 21:00): repeat on BAliBASE (real data, trained separately) the OrthoMaM checks that
# run_balibase.sh (D vs E, within-aligner, two-part) and night 25 (consistency) do not cover. ONE training at a time.
#  0. build 2 control tables (new files only)          5. A3: one model per aligner, D and E, 5 seeds
#  1. controls D-12 and D-16+pairs, 10 seeds          6. Random Forest D, E, E-LearnedSoP, 3 seeds
#  2. E-LearnedSoP and E-learnedgap, 10 seeds         7. aligner analysis + Step B (no training)
#  3. Model 1: D, E, E-LearnedSoP, E-pairnorm, 5 seeds 8. comparisons (paper metric, bootstrap, within-aligner)
#  4. A2: aligner one-hot, D and E, 5 seeds
# A failed quick test skips only that check. Resumable. Run with:  bash run_night_27oct.sh
cd "$(dirname "$0")/.."
mkdir -p logs
S3=12345,1,2; S5=12345,1,2,3,4; S10=12345,1,2,3,4,5,6,7,8,9
wait_free() { while pgrep -f "run_history.py|run_optuna.py|run_tuned.py|run_fair.py|run_rf.py|run_balibase.sh|run_night_25oct.sh|run_night_26oct.sh" > /dev/null; do
  echo "$(date '+%H:%M') another training is running - waiting 5 min"; sleep 300; done; }
quick() {  # quick <name> [flags...]  -> 0 if ok
  local n=$1; shift
  python run_history.py $n "$@" --quick > logs/${n}_night27_quick.log 2>&1 && grep -- "->" logs/${n}_night27_quick.log && return 0
  echo "!! quick test $n $* failed - skipping this check"; tail -12 logs/${n}_night27_quick.log; return 1
}
train() { local n=$1 seeds=$2; shift 2; python run_history.py $n --seeds $seeds "$@" >> logs/${n}$( [ "$*" ] && echo "_$(echo $* | tr -d ' -')" )_night27.log 2>&1 || echo "!! $n $* failed"; echo "$(date '+%H:%M') $n $* done"; }
cmp() { echo "--- $1 vs $2 ---"; python paper_metrics.py --compare $1 $2; }
wait_free

echo "=== $(date '+%H:%M') 0. control tables ==="
python build_balibase_controls.py || { echo "!! build failed - stopping"; exit 1; }

echo "=== $(date '+%H:%M') 1. controls (Ch 5) ==="
quick balibase_d_m12 && train balibase_d_m12 $S10
quick balibase_e_unw && train balibase_e_unw $S10

echo "=== $(date '+%H:%M') 2. E variants (Ch 3, Ch 5) ==="
quick balibase_e_learned && train balibase_e_learned $S10
quick balibase_e_learnedgap && train balibase_e_learnedgap $S10

echo "=== $(date '+%H:%M') 3. Model 1 (Ch 4) ==="
if quick balibase_e_pairnorm --config model1; then
  for N in balibase_d balibase_e balibase_e_learned balibase_e_pairnorm; do train $N $S5 --config model1; done
fi

echo "=== $(date '+%H:%M') 4. A2 aligner one-hot (Ch 7) ==="
if quick balibase_d --within-aligner --aligner-onehot; then
  for N in balibase_d balibase_e; do train $N $S5 --within-aligner --aligner-onehot; done
fi

echo "=== $(date '+%H:%M') 5. A3 one model per aligner (Ch 7) ==="
if quick balibase_d --within-aligner --aligner baliphy; then
  for N in balibase_d balibase_e; do for A in mafft prank muscle baliphy; do train $N $S5 --within-aligner --aligner $A; done; done
fi

echo "=== $(date '+%H:%M') 6. Random Forest (Ch 3) ==="
if python run_rf.py balibase_d --quick > logs/balibase_rf_night27_quick.log 2>&1; then
  for N in balibase_d balibase_e balibase_e_learned; do
    python run_rf.py $N --seeds $S3 >> logs/${N}_rf_night27.log 2>&1 || echo "!! rf $N failed"; echo "$(date '+%H:%M') rf $N done"
  done
else echo "!! RF quick test failed - skipped"; tail -12 logs/balibase_rf_night27_quick.log; fi

echo "=== $(date '+%H:%M') 7. aligner analysis + Step B (Ch 7, no training) ==="
python aligner_analysis.py --dataset balibase > logs/aligner_analysis_balibase.log 2>&1 || echo "!! aligner_analysis failed"
python within_aligner_features.py --dataset balibase > logs/within_aligner_features_balibase.log 2>&1 || echo "!! within_aligner_features failed"

echo "=== $(date '+%H:%M') 8. comparisons ==="
python paper_metrics.py > logs/paper_metrics_night27.log 2>&1
cmp balibase_d_hist balibase_d_m12_hist          # control: D - 12, nothing added
cmp balibase_e_hist balibase_e_unw_hist          # control: E without the 4 gap SoP
cmp balibase_d_hist balibase_e_learned_hist
cmp balibase_e_unw_hist balibase_e_learnedgap_hist
cmp balibase_d_model1_hist balibase_e_model1_hist
cmp balibase_d_model1_hist balibase_e_pairnorm_model1_hist
python family_bootstrap.py balibase_d_hist balibase_e_learned_hist || echo "!! bootstrap failed"
python within_aligner_compare.py balibase_d_wa_hist balibase_d_wa_oh_hist
python within_aligner_compare.py balibase_d_wa_hist "balibase_d_wa_{al}only_hist"
python within_aligner_compare.py "balibase_d_wa_{al}only_hist" "balibase_e_wa_{al}only_hist"
grep -h -- "->" logs/balibase_*_night27.log | tail -40
echo "=== $(date '+%H:%M') all done ==="
