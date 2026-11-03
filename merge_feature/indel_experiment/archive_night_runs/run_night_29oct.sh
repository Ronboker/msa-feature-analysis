#!/bin/bash
# Night 29 Oct, ONE training at a time:
#  1. OrthoMaM within-aligner D_cons: Kendall and approx-NDCG (best of the 5-seed screen) -> 10 paired seeds
#     (seeds 5-9 for both losses AND the usual-loss base model_d_cons_wa)
#  2. BAliBASE E_gap21 = D - 12 subst SoP + only the 21 gap pairs (the 210 amino-acid pairs overfit there), 10 seeds,
#     vs D, E and D - 12
# Run with:  nohup bash run_night_29oct.sh > logs/run_night_29oct.log 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs
S10=12345,1,2,3,4,5,6,7,8,9; S59=5,6,7,8,9
while pgrep -f "run_night_28oct.sh|run_baliphy_next.sh|run_balibase_ladder.sh|run_history.py|run_optuna.py|run_tuned.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%a %H:%M') other runs still going - waiting 10 min"; sleep 600; done
echo "=== $(date '+%a %H:%M') 1. Kendall / approx-NDCG -> 10 seeds (within-aligner D_cons) ==="
python run_history.py model_d_cons --within-aligner --seeds $S59 >> logs/n29_wa_base.log 2>&1 || echo "!! base seeds 5-9 failed"
echo "$(date '+%H:%M') base done"
for L in kendall_loss approx_ndcg_loss; do
  python run_history.py model_d_cons --within-aligner --loss $L --seeds $S59 >> logs/n29_wa_${L}.log 2>&1 || echo "!! $L seeds 5-9 failed"
  echo "--- $(date '+%H:%M') within-aligner + consistency, 10 paired seeds: usual loss vs $L ---"
  python within_aligner_compare.py model_d_cons_wa_hist model_d_cons_wa_${L%_loss}_hist
  python eval_baliphy.py model_d_cons_wa_hist model_d_cons_wa_${L%_loss}_hist
done
echo "=== $(date '+%a %H:%M') 2. BAliBASE E with only the 21 gap pairs ==="
python build_balibase_egap21.py || { echo "!! build failed"; exit 1; }
if python run_history.py balibase_e_gap21 --quick > logs/n29_egap21_quick.log 2>&1; then
  python run_history.py balibase_e_gap21 --seeds $S10 >> logs/n29_egap21.log 2>&1 || echo "!! E_gap21 failed"
  for B in balibase_d_hist balibase_e_hist balibase_d_m12_hist; do
    echo; echo "################ $B -> balibase_e_gap21_hist"
    python paper_metrics.py --compare $B balibase_e_gap21_hist | grep -E "vs|metric|closer_than_SoP|closer_than_BAli|pearson|pick_dseq"
    python family_bootstrap.py $B balibase_e_gap21_hist | grep -E "new - base"
    python within_aligner_compare.py $B balibase_e_gap21_hist | grep -E "paired|metric|spearman_"
  done
else echo "!! quick test failed"; tail -12 logs/n29_egap21_quick.log; fi
echo "=== $(date '+%a %H:%M') all done ==="
