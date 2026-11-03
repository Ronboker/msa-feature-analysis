#!/bin/bash
# Night 28 Oct (OrthoMaM, D_cons, ONE training at a time):
#  1. BAli-Phy-only model + weighted RankNet / hybrid weighted RankNet -> 10 paired seeds (seeds 5-9 for both losses AND the
#     usual-loss base). In the 5-seed screen they improved the PICK inside BAli-Phy 5/5 (regret .39 -> .30-.32) but step 7
#     screened by Spearman only, so they were not extended.
#  2. "Step 8": the other lab losses (RankNet / ListNet / NDCG direction fixed 25 Oct) on the within-aligner D_cons, 5 seeds,
#     compared per aligner with the usual loss.
# Run with:  nohup bash run_night_28oct.sh > logs/run_night_28oct.log 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs
S5=12345,1,2,3,4; S59=5,6,7,8,9
while pgrep -f "run_baliphy_next.sh|run_balibase_ladder.sh|run_history.py|run_optuna.py|run_tuned.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%a %H:%M') other runs still going - waiting 10 min"; sleep 600; done
echo "=== $(date '+%a %H:%M') 1. BAli-Phy-only + RankNet losses -> 10 seeds ==="
BA="--within-aligner --aligner baliphy"
python run_history.py model_d_cons $BA --seeds $S59 >> logs/n28_baliphyonly_base.log 2>&1 || echo "!! base seeds 5-9 failed"
echo "$(date '+%H:%M') base done"
for L in weighted_ranknet_loss hybrid_weighted_ranknet_loss; do
  python run_history.py model_d_cons $BA --loss $L --seeds $S59 >> logs/n28_baliphyonly_${L}.log 2>&1 || echo "!! $L seeds 5-9 failed"
  echo "$(date '+%H:%M') $L done"
  echo "--- BAli-Phy-only, 10 paired seeds: usual loss vs $L ---"
  python eval_baliphy.py model_d_cons_wa_baliphyonly_hist model_d_cons_wa_baliphyonly_${L%_loss}_hist
done
echo "=== $(date '+%a %H:%M') 2. the other lab losses (direction fixed), within-aligner D_cons, 5 seeds ==="
for L in ranknet_loss hybrid_mse_ranknet_loss kendall_loss listnet_loss approx_ndcg_loss hybrid_mse_approx_ndcg_loss; do
  T=${L%_loss}
  if python run_history.py model_d_cons --within-aligner --loss $L --quick > logs/n28_${L}_quick.log 2>&1; then
    python run_history.py model_d_cons --within-aligner --loss $L --seeds $S5 >> logs/n28_wa_${L}.log 2>&1 || echo "!! wa $L failed"
    echo "--- $(date '+%H:%M') within-aligner + consistency, per aligner: usual loss vs $L ---"
    python within_aligner_compare.py model_d_cons_wa_hist model_d_cons_wa_${T}_hist
    python eval_baliphy.py model_d_cons_wa_hist model_d_cons_wa_${T}_hist
  else echo "!! quick test $L failed"; tail -12 logs/n28_${L}_quick.log; fi
done
echo "=== $(date '+%a %H:%M') all done ==="
