#!/bin/bash
# After run_all_now.sh (waits for it): improving the ranking INSIDE BAli-Phy, deep-learning only, ONE training at a time.
#  5. A3 + consistency: one model per aligner, trained within the aligner, on the consistency tables (D_cons, E_cons), 5 seeds
#  6c. MIXED loss = usual loss + W x weighted RankNet (W 0.05, 0.2): BAli-Phy-only, normal and within-aligner, D_cons, 5 seeds
#  6b. the same two losses for the normal Model 2 and the within-aligner model (all aligners), D_cons, 5 seeds
#  7. the best variant of each model (if it beats the usual loss in the 5-seed screen) -> seeds 5-9 -> 10 paired seeds
#  8. only if 7 found no winner: ranknet, hybrid_mse_ranknet, kendall, listnet, approx_ndcg, hybrid_mse_approx_ndcg (within-aligner D_cons, 5 seeds)
#  6. BAli-Phy-only model (D_cons) with ranking losses from the lab code: weighted RankNet (pairwise, top-weighted) and
#     hybrid weighted RankNet (+ best-MSA term + margin), 5 seeds; compared with the same model trained with the usual custom_mse
# Run with:  nohup bash run_baliphy_next.sh > logs/run_baliphy_next.log 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs
S5=12345,1,2,3,4
while pgrep -f "run_all_now.sh|run_night_25oct.sh|run_night_26oct.sh|run_night_27oct.sh|run_history.py|run_optuna.py|run_rf.py|run_fair.py" > /dev/null; do
  echo "$(date '+%a %H:%M') other runs still going - waiting 10 min"; sleep 600; done
echo "=== $(date '+%a %H:%M') 5. A3 + consistency ==="
if python run_history.py model_d_cons --within-aligner --aligner baliphy --quick > logs/a3cons_quick.log 2>&1; then
  for N in model_d_cons model_e_cons; do for A in mafft prank muscle baliphy; do
    python run_history.py $N --within-aligner --aligner $A --seeds $S5 >> logs/${N}_a3_${A}.log 2>&1 || echo "!! $N $A failed"
    echo "$(date '+%H:%M') $N $A done"; done; done
  echo "--- A3 (no consistency) vs A3 + consistency, Model D ---"
  python within_aligner_compare.py "model_d_wa_{al}only_hist" "model_d_cons_wa_{al}only_hist"
  echo "--- within-aligner + consistency vs A3 + consistency (does one model per aligner add?) ---"
  python within_aligner_compare.py model_d_cons_wa_hist "model_d_cons_wa_{al}only_hist"
  echo "--- A3 + consistency: D vs E (Ron's main question) ---"
  python within_aligner_compare.py "model_d_cons_wa_{al}only_hist" "model_e_cons_wa_{al}only_hist"
else echo "!! A3 quick test failed"; tail -12 logs/a3cons_quick.log; fi
echo "=== $(date '+%a %H:%M') 6. BAli-Phy-only model with ranking losses ==="
for L in weighted_ranknet_loss hybrid_weighted_ranknet_loss; do
  if python run_history.py model_d_cons --within-aligner --aligner baliphy --loss $L --quick > logs/loss_${L}_quick.log 2>&1; then
    python run_history.py model_d_cons --within-aligner --aligner baliphy --loss $L --seeds $S5 >> logs/model_d_cons_baliphy_${L}.log 2>&1 || echo "!! $L failed"
    echo "$(date '+%H:%M') $L done"
    python eval_baliphy.py model_d_cons_wa_baliphyonly_hist model_d_cons_wa_baliphyonly_${L%_loss}_hist
  else echo "!! quick test $L failed"; tail -12 logs/loss_${L}_quick.log; fi
done
echo "=== $(date '+%a %H:%M') 6b. the same losses for the general models (all aligners) ==="
for L in weighted_ranknet_loss hybrid_weighted_ranknet_loss; do
  T=${L%_loss}
  if python run_history.py model_d_cons --loss $L --quick > logs/loss_${L}_general_quick.log 2>&1; then
    python run_history.py model_d_cons --loss $L --seeds $S5 >> logs/model_d_cons_${L}.log 2>&1 || echo "!! normal $L failed"
    python run_history.py model_d_cons --within-aligner --loss $L --seeds $S5 >> logs/model_d_cons_wa_${L}.log 2>&1 || echo "!! wa $L failed"
    echo "$(date '+%H:%M') general $L done"
    echo "--- normal Model 2 + consistency: custom_mse vs $L (paper metric) ---"
    python paper_metrics.py --compare model_d_cons_hist model_d_cons_${T}_hist
    python eval_baliphy.py model_d_cons_hist model_d_cons_${T}_hist
    echo "--- within-aligner + consistency: custom_mse vs $L ---"
    python within_aligner_compare.py model_d_cons_wa_hist model_d_cons_wa_${T}_hist
  else echo "!! general quick test $L failed"; tail -12 logs/loss_${L}_general_quick.log; fi
done
echo "=== $(date '+%a %H:%M') 6c. MIXED loss: usual loss + W x weighted RankNet (W = 0.05, 0.2) ==="
for W in 0.05 0.2; do
  if python run_history.py model_d_cons --mix-rank $W --quick > logs/mixrank_${W}_quick.log 2>&1; then
    python run_history.py model_d_cons --within-aligner --aligner baliphy --mix-rank $W --seeds $S5 >> logs/model_d_cons_baliphy_mixrank${W}.log 2>&1 || echo "!! baliphy mix $W failed"
    python run_history.py model_d_cons --mix-rank $W --seeds $S5 >> logs/model_d_cons_mixrank${W}.log 2>&1 || echo "!! normal mix $W failed"
    python run_history.py model_d_cons --within-aligner --mix-rank $W --seeds $S5 >> logs/model_d_cons_wa_mixrank${W}.log 2>&1 || echo "!! wa mix $W failed"
    echo "$(date '+%H:%M') mix $W done"
    echo "--- BAli-Phy-only: usual loss vs mixed $W ---"
    python eval_baliphy.py model_d_cons_wa_baliphyonly_hist model_d_cons_wa_baliphyonly_mixrank${W}_hist
    echo "--- normal Model 2 + consistency: usual vs mixed $W ---"
    python paper_metrics.py --compare model_d_cons_hist model_d_cons_mixrank${W}_hist
    python eval_baliphy.py model_d_cons_hist model_d_cons_mixrank${W}_hist
    echo "--- within-aligner + consistency: usual vs mixed $W ---"
    python within_aligner_compare.py model_d_cons_wa_hist model_d_cons_wa_mixrank${W}_hist
  else echo "!! mixed-loss quick test $W failed"; tail -15 logs/mixrank_${W}_quick.log; fi
done
echo "--- for reference: within-aligner D_cons (all aligners in one model) vs BAli-Phy-only D_cons ---"
python eval_baliphy.py model_d_cons_wa_hist model_d_cons_wa_baliphyonly_hist
echo "=== $(date '+%a %H:%M') 7. extend the winners to 10 seeds (seeds 5-9 for the winner and for its usual-loss base) ==="
python pick_best_variant.py | tee logs/pick_best_variant.txt
grep '^WINNER|' logs/pick_best_variant.txt > logs/winners.txt
while IFS='|' read -r _ FAM BASE NEW BARGS NARGS <&3; do
  echo "--- $(date '+%H:%M') winner for $FAM: $NEW (base $BASE) ---"
  if [ ! -d "models/${BASE}_seed9" ]; then
    python run_history.py model_d_cons $BARGS --seeds 5,6,7,8,9 >> logs/ext10_${BASE}.log 2>&1 || echo "!! base $BASE seeds 5-9 failed"; fi
  python run_history.py model_d_cons $NARGS --seeds 5,6,7,8,9 >> logs/ext10_${NEW}.log 2>&1 || echo "!! $NEW seeds 5-9 failed"
  echo "--- $(date '+%H:%M') $FAM, 10 paired seeds: usual loss vs $NEW ---"
  python eval_baliphy.py $BASE $NEW
  if [ "$FAM" = normal ]; then python paper_metrics.py --compare $BASE $NEW; fi
  if [ "$FAM" = wa ]; then python within_aligner_compare.py $BASE $NEW; fi
done 3< logs/winners.txt
[ -s logs/winners.txt ] || echo "no winner in the 5-seed screen -> nothing extended to 10 seeds"
echo "=== $(date '+%a %H:%M') 8. ONLY IF step 7 found no winner: the other lab losses (direction fixed), within-aligner D_cons, 5 seeds ==="
if [ ! -s logs/winners.txt ] || [ "${FORCE_STEP8:-0}" = 1 ]; then
  for L in ranknet_loss hybrid_mse_ranknet_loss kendall_loss listnet_loss approx_ndcg_loss hybrid_mse_approx_ndcg_loss; do
    T=${L%_loss}
    if python run_history.py model_d_cons --within-aligner --loss $L --quick > logs/loss8_${L}_quick.log 2>&1; then
      python run_history.py model_d_cons --within-aligner --loss $L --seeds $S5 >> logs/model_d_cons_wa_${L}.log 2>&1 || echo "!! wa $L failed"
      echo "--- $(date '+%H:%M') within-aligner + consistency, per aligner: usual loss vs $L ---"
      python within_aligner_compare.py model_d_cons_wa_hist model_d_cons_wa_${T}_hist
      python eval_baliphy.py model_d_cons_wa_hist model_d_cons_wa_${T}_hist
    else echo "!! quick test $L failed"; tail -12 logs/loss8_${L}_quick.log; fi
  done
else echo "step 7 found a winner -> step 8 skipped (run it anyway with FORCE_STEP8=1)"; fi
echo "=== $(date '+%a %H:%M') all done ==="
