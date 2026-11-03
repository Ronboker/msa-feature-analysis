#!/bin/bash
# Night 30->31 Oct: the FULL combination (consistency D_cons + one model per aligner + hybrid weighted RankNet + two-stage
# pipeline), on OrthoMaM and on BAliBASE. ONE training at a time. Only new model folders / result files are written.
#  1. OrthoMaM: per-aligner D_cons with hybrid weighted RankNet for mafft/prank/muscle, 10 seeds (BAli-Phy already has 10),
#     and the usual-loss per-aligner models extended to seeds 5-9 -> 10 paired seeds for everything.
#  2. BAliBASE: per-aligner D_cons, usual loss and hybrid weighted RankNet, 4 aligners x 10 seeds.
#  3. Evaluation: within_aligner_compare.py (per aligner, usual vs hybrid) and two_part_pick_al.py (pipeline:
#     normal Model 2 picks the aligner, the per-aligner model picks the MSA) vs the normal Model 2, same seeds.
# Run with:  nohup bash run_night_31oct.sh > logs/run_night_31oct.log 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs
PY=/opt/homebrew/Caskroom/miniforge/base/envs/dl_model_env/bin/python   # the env of all earlier nights
S10=12345,1,2,3,4,5,6,7,8,9; S59=5,6,7,8,9
H=hybrid_weighted_ranknet_loss
while pgrep -f "run_night_2|run_history.py|run_optuna.py|run_tuned.py|run_fair.py|run_rf.py" > /dev/null; do
  echo "$(date '+%a %H:%M') other runs still going - waiting 10 min"; sleep 600; done

echo "=== $(date '+%a %H:%M') 1. OrthoMaM per-aligner D_cons: usual loss seeds 5-9, hybrid weighted RankNet 10 seeds ==="
for AL in mafft prank muscle; do
  "$PY" run_history.py model_d_cons --within-aligner --aligner $AL --seeds $S59 >> logs/n31_om_${AL}_base.log 2>&1 \
    || echo "!! OrthoMaM $AL usual seeds 5-9 failed"
  "$PY" run_history.py model_d_cons --within-aligner --aligner $AL --loss $H --seeds $S10 >> logs/n31_om_${AL}_hybrid.log 2>&1 \
    || echo "!! OrthoMaM $AL hybrid failed"
  echo "$(date '+%H:%M') OrthoMaM $AL done"
done
echo "--- OrthoMaM per aligner: usual loss vs hybrid weighted RankNet (10 paired seeds) ---"
"$PY" within_aligner_compare.py "model_d_cons_wa_{al}only_hist" "model_d_cons_wa_{al}only_hybrid_weighted_ranknet_hist"
echo "--- OrthoMaM pipeline: A = one within model, B = per-aligner usual loss, C = per-aligner hybrid (full combination) ---"
"$PY" two_part_pick_al.py model_d_cons_hist model_d_cons_wa_hist "model_d_cons_wa_{al}only_hist" \
  "model_d_cons_wa_{al}only_hybrid_weighted_ranknet_hist"

echo "=== $(date '+%a %H:%M') 2. BAliBASE per-aligner D_cons: usual loss and hybrid weighted RankNet, 10 seeds ==="
if "$PY" run_history.py balibase_d_cons --within-aligner --aligner mafft --loss $H --quick > logs/n31_bb_quick.log 2>&1; then
  for AL in mafft prank muscle baliphy; do
    "$PY" run_history.py balibase_d_cons --within-aligner --aligner $AL --seeds $S10 >> logs/n31_bb_${AL}_base.log 2>&1 \
      || echo "!! BAliBASE $AL usual failed"
    "$PY" run_history.py balibase_d_cons --within-aligner --aligner $AL --loss $H --seeds $S10 >> logs/n31_bb_${AL}_hybrid.log 2>&1 \
      || echo "!! BAliBASE $AL hybrid failed"
    echo "$(date '+%H:%M') BAliBASE $AL done"
  done
  echo "--- BAliBASE per aligner: usual loss vs hybrid weighted RankNet (10 paired seeds) ---"
  "$PY" within_aligner_compare.py "balibase_d_cons_wa_{al}only_hist" "balibase_d_cons_wa_{al}only_hybrid_weighted_ranknet_hist"
  echo "--- BAliBASE pipeline: A = per-aligner usual loss, B = per-aligner hybrid (full combination) ---"
  "$PY" two_part_pick_al.py balibase_d_cons_hist "balibase_d_cons_wa_{al}only_hist" \
    "balibase_d_cons_wa_{al}only_hybrid_weighted_ranknet_hist"
else echo "!! BAliBASE quick test failed"; tail -15 logs/n31_bb_quick.log; fi
echo "=== $(date '+%a %H:%M') all done ==="
