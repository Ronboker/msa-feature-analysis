#!/bin/bash
# BAliBASE "ladder" - the same model sets as on OrthoMaM, to see what each part adds (Model 2, 10 paired seeds):
#   D (all SoP) | D-12 (no subst SoP) | E (D-12 + 231 pairs) | A (no SoP except 4 gap + 231 pairs) | E-4gap
#   + consistency: D_cons | E_cons | A_cons ;  B (only 21 gap pairs) | C (no SoP at all) | Merged (D + pairs)
#   + D_noguid / E_noguid = D / E without the 2 GUIDANCE columns the lab's BAliBASE table has (OrthoMaM-like D and E)
# New trainings (10 seeds): A, A_cons, D_noguid, E_noguid, C, B, Merged; Model 1 A (5 seeds); RF A. Rest = comparisons only.
# Waits for run_baliphy_next.sh and any other training (ONE training at a time).
# Run with:  nohup bash run_balibase_ladder.sh > logs/run_balibase_ladder.log 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs
S3=12345,1,2; S10=12345,1,2,3,4,5,6,7,8,9
while pgrep -f "run_baliphy_next.sh|run_history.py|run_optuna.py|run_tuned.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%a %H:%M') other runs still going - waiting 10 min"; sleep 600; done
echo "=== $(date '+%a %H:%M') 0. BAliBASE Model A tables ==="
python build_balibase_a.py || { echo "!! build failed - stopping"; exit 1; }
python build_balibase_bc.py || { echo "!! build B/C/noguid failed - stopping"; exit 1; }
echo "=== $(date '+%a %H:%M') 1. train (10 seeds) + Model 1 A + RF A ==="
for N in balibase_a balibase_a_cons balibase_d_noguid balibase_e_noguid balibase_c balibase_b balibase_merged; do
  if python run_history.py $N --quick > logs/${N}_ladder_quick.log 2>&1; then
    python run_history.py $N --seeds $S10 >> logs/${N}_ladder.log 2>&1 || echo "!! $N failed"; echo "$(date '+%H:%M') $N done"
  else echo "!! quick test $N failed"; tail -12 logs/${N}_ladder_quick.log; fi
done
python run_history.py balibase_a --config model1 --seeds 12345,1,2,3,4 >> logs/balibase_a_model1_ladder.log 2>&1 || echo "!! Model 1 A failed"
python run_rf.py balibase_a --seeds $S3 >> logs/balibase_a_rf_ladder.log 2>&1 || echo "!! rf A failed"
echo "=== $(date '+%a %H:%M') 2. the ladder: paper metric (10 paired seeds) + family bootstrap + within-aligner Spearman ==="
step() {  # step "<question>" BASE NEW
  echo; echo "################ $1 :  $2  ->  $3"
  python paper_metrics.py --compare $2 $3 | grep -E "vs|metric|closer_than_SoP|closer_than_BAli|pearson|pick_dseq"
  python family_bootstrap.py $2 $3 | grep -E "new - base"
  python within_aligner_compare.py $2 $3 | grep -E "paired|metric|spearman_"
}
step "L0a what do the lab's 2 GUIDANCE columns give D? (D_noguid vs D)" balibase_d_noguid_hist balibase_d_hist
step "L0b what do they give E?               (E_noguid vs E)"  balibase_e_noguid_hist balibase_e_hist
step "L0c OrthoMaM-like D vs E (no GUIDANCE)  (D_noguid vs E_noguid)" balibase_d_noguid_hist balibase_e_noguid_hist
step "L1 do the 12 subst SoP matter?          (D vs D-12)"      balibase_d_hist      balibase_d_m12_hist
step "L2 do the pairs replace those 12?       (D vs E)"         balibase_d_hist      balibase_e_hist
step "L3 do the pairs replace ALL subst SoP?  (D vs A)"         balibase_d_hist      balibase_a_hist
step "L4 the 72 combined SoP beyond the 12    (E vs A)"         balibase_e_hist      balibase_a_hist
step "L5 do the 4 gap SoP matter?             (E vs E-4gap)"    balibase_e_hist      balibase_e_unw_hist
step "L6a consistency in D                    (D vs D_cons)"    balibase_d_hist      balibase_d_cons_hist
step "L6b consistency in E                    (E vs E_cons)"    balibase_e_hist      balibase_e_cons_hist
step "L6c consistency in A                    (A vs A_cons)"    balibase_a_hist      balibase_a_cons_hist
step "L7a with consistency: D vs E            (D_cons vs E_cons)" balibase_d_cons_hist balibase_e_cons_hist
step "L7b with consistency: D vs A            (D_cons vs A_cons)" balibase_d_cons_hist balibase_a_cons_hist
step "L8 adding the pairs to D               (D vs Merged)"   balibase_d_hist      balibase_merged_hist
step "L9 the 210 amino-acid pairs in A        (A vs B)"        balibase_a_hist      balibase_b_hist
step "L10 the 4 gap SoP in A                  (A vs C)"        balibase_a_hist      balibase_c_hist
echo; echo "################ L11 Model 1: D vs A"
python paper_metrics.py --compare balibase_d_model1_hist balibase_a_model1_hist | grep -E "vs|metric|closer_than_SoP|outperformed|pearson|pick_dseq"
echo; echo "--- RF test per-batch r (D, E, E-LearnedSoP from night 27; A now) ---"
grep -h -- "-> RF" logs/balibase_d_rf_night27.log logs/balibase_e_rf_night27.log logs/balibase_a_rf_ladder.log 2>/dev/null
echo "=== $(date '+%a %H:%M') all done ==="
