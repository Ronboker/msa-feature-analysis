#!/bin/bash
# Steps A2 + A3 (23 Oct). Main question in every design: can Model E (pairs instead of the 12 SoP) replace Model D?
#  A2: within-aligner Model 2 + 4 aligner 0/1 columns (--within-aligner --aligner-onehot), D and E, 5 seeds.
#      Runs right after run_within_aligner.sh (Step A), before the 23:00 night runs (~2 h).
#  A3: one model per aligner (--within-aligner --aligner X), D and E, 5 seeds x 4 aligners.
#  A confirmation: seeds 5-9 for D_wa and E_wa (~1 h, before 23:00) -> 10 paired seeds.
#      A3 runs AFTER the night runs (run_confirm_learned.sh, run_learned231.sh) - ~2.5 h.
# Mac only, one training at a time, resumable (finished seeds are skipped).
cd "$(dirname "$0")/.."
mkdir -p logs
SEEDS=12345,1,2,3,4
TRAIN='run_within_aligner\.sh|run_history.py|run_optuna.py|run_tuned.py|run_fair.py|run_rf.py'
while pgrep -f "$TRAIN" > /dev/null; do
  echo "$(date '+%H:%M') Step A or another training is running - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') quick tests A2 + A3 ==="
python run_history.py model_d --within-aligner --aligner-onehot --quick > logs/model_d_wa_oh_quick_test.log 2>&1 \
  && grep -- "->" logs/model_d_wa_oh_quick_test.log || { echo "!! A2 quick test failed"; tail -15 logs/model_d_wa_oh_quick_test.log; exit 1; }
python run_history.py model_d --within-aligner --aligner baliphy --quick > logs/model_d_wa_baliphyonly_quick_test.log 2>&1 \
  && grep -E -- "->|--aligner" logs/model_d_wa_baliphyonly_quick_test.log || { echo "!! A3 quick test failed"; tail -15 logs/model_d_wa_baliphyonly_quick_test.log; exit 1; }

echo "=== $(date '+%H:%M') A2: aligner 0/1 columns, D and E, 5 seeds ==="
for N in model_d model_d_subst2pairs; do
  python run_history.py $N --within-aligner --aligner-onehot --seeds $SEEDS >> "logs/${N}_wa_oh_hist.log" 2>&1 || echo "!! $N A2 failed"
  echo "$(date '+%H:%M') $N A2 done"; grep -- "->" "logs/${N}_wa_oh_hist.log" | tail -5
done
echo "--- A2: Model D vs Model E (main question) ---"
python within_aligner_compare.py model_d_wa_oh_hist model_d_subst2pairs_wa_oh_hist
echo "--- A2 vs A (do the aligner columns help?) ---"
python within_aligner_compare.py model_d_wa_hist model_d_wa_oh_hist
python within_aligner_compare.py model_d_subst2pairs_wa_hist model_d_subst2pairs_wa_oh_hist

echo "=== $(date '+%H:%M') Step A confirmation: seeds 5-9 for D and E within-aligner (-> 10 paired seeds, ~1 h) ==="
for N in model_d model_d_subst2pairs; do
  python run_history.py $N --within-aligner --seeds 5,6,7,8,9 >> "logs/${N}_wa_hist.log" 2>&1 || echo "!! $N seeds 5-9 failed"
  echo "$(date '+%H:%M') $N wa seeds 5-9 done"; grep -- "->" "logs/${N}_wa_hist.log" | tail -5
done
echo "--- Step A, 10 seeds: Model D vs Model E inside each aligner (main question; |t| > 2.26) ---"
python within_aligner_compare.py model_d_wa_hist model_d_subst2pairs_wa_hist

echo "=== $(date '+%H:%M') A3 waits for the night runs ==="
while pgrep -f "run_confirm_learned|run_learned231|$TRAIN" > /dev/null; do
  echo "$(date '+%H:%M') night runs still going - waiting 5 min"; sleep 300
done
echo "=== $(date '+%H:%M') A3: one model per aligner, D and E, 5 seeds ==="
for A in baliphy mafft prank muscle; do
  for N in model_d model_d_subst2pairs; do
    python run_history.py $N --within-aligner --aligner $A --seeds $SEEDS >> "logs/${N}_wa_${A}only_hist.log" 2>&1 || echo "!! $N A3 $A failed"
    echo "$(date '+%H:%M') $N A3 $A done"; grep -- "->" "logs/${N}_wa_${A}only_hist.log" | tail -5
  done
done
echo "--- A3: Model D vs Model E (main question) ---"
python within_aligner_compare.py 'model_d_wa_{al}only_hist' 'model_d_subst2pairs_wa_{al}only_hist'
echo "--- A3 vs A ---"
python within_aligner_compare.py model_d_wa_hist 'model_d_wa_{al}only_hist'
python within_aligner_compare.py model_d_subst2pairs_wa_hist 'model_d_subst2pairs_wa_{al}only_hist'
echo "--- two-part pick on 10 seeds (normal Model 2 seeds 5-9 come from tonight's run_confirm_learned.sh) ---"
python two_part_pick.py model_d_hist model_d_wa_hist model_d_subst2pairs_hist model_d_subst2pairs_wa_hist
echo "=== $(date '+%H:%M') all done ==="
