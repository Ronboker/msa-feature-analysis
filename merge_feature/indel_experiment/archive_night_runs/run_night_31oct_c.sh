#!/bin/bash
# Night 31 Oct, part C (starts after run_night_31oct_b.sh): (1) 10 seeds for every comparison in the report that had 5,
# (2) the sequence-weighted pair counts (only if build_weighted_csvs.py has made the tables). One training at a time.
# Run with:  nohup bash run_night_31oct_c.sh > logs/run_night_31oct_c.log 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs
PY=/opt/homebrew/Caskroom/miniforge/base/envs/dl_model_env/bin/python
S10=12345,1,2,3,4,5,6,7,8,9                      # run_history.py skips seeds that are already done
while pgrep -f "run_night_31oct.sh|run_night_31oct_b.sh|run_history.py" > /dev/null; do
  echo "$(date '+%a %H:%M') other runs still going - waiting 10 min"; sleep 600; done

echo "=== $(date '+%a %H:%M') 1. 10 seeds for the 5-seed comparisons ==="
for AL in mafft prank muscle baliphy; do                                   # Table 12: one model per aligner (OrthoMaM)
  "$PY" run_history.py model_d --within-aligner --aligner $AL --seeds $S10 >> logs/n31c_om_d_${AL}.log 2>&1 || echo "!! model_d $AL failed"
done
"$PY" run_history.py model_d_cons --within-aligner --loss ranknet_loss --seeds $S10 >> logs/n31c_ranknet.log 2>&1 || echo "!! ranknet failed"
"$PY" run_history.py balibase_d --within-aligner --seeds $S10 >> logs/n31c_bb_d_wa.log 2>&1 || echo "!! balibase_d wa failed"
"$PY" run_history.py balibase_e --within-aligner --seeds $S10 >> logs/n31c_bb_e_wa.log 2>&1 || echo "!! balibase_e wa failed"
for DS in model_d model_d_subst2pairs model_e_pairnorm; do                 # Model 1: raw vs normalized counts
  "$PY" run_history.py $DS --config model1 --seeds $S10 >> logs/n31c_${DS}_model1.log 2>&1 || echo "!! $DS model1 failed"
done
"$PY" run_history.py model_a --seeds $S10 >> logs/n31c_model_a.log 2>&1 || echo "!! model_a failed"   # base for A_w
echo "$(date '+%H:%M') trainings done - comparisons (10 paired seeds)"
"$PY" paper_metrics.py > logs/n31c_paper_metrics.log 2>&1
echo "--- Table 12 steps (OrthoMaM) ---"
"$PY" within_aligner_compare.py model_d_hist model_d_wa_hist
"$PY" within_aligner_compare.py model_d_wa_hist "model_d_wa_{al}only_hist"
"$PY" within_aligner_compare.py "model_d_wa_{al}only_hist" "model_d_cons_wa_{al}only_hist"
echo "--- RankNet vs usual loss ---"
"$PY" within_aligner_compare.py model_d_cons_wa_hist model_d_cons_wa_ranknet_hist
echo "--- BAliBASE within-aligner + pipeline ---"
"$PY" within_aligner_compare.py balibase_d_hist balibase_d_wa_hist
"$PY" two_part_pick.py balibase_d_hist balibase_d_wa_hist balibase_e_hist balibase_e_wa_hist
echo "--- Model 1: D vs E (raw counts) vs E normalized ---"
"$PY" paper_metrics.py --compare model_d_model1_hist model_d_subst2pairs_model1_hist
"$PY" paper_metrics.py --compare model_d_subst2pairs_model1_hist model_e_pairnorm_model1_hist
"$PY" paper_metrics.py --compare model_d_model1_hist model_e_pairnorm_model1_hist

echo "=== $(date '+%a %H:%M') 2. sequence-weighted pair counts ==="
while pgrep -f "run_weighted.sh|stream_weighted_pairs.py|build_weighted_csvs.py" > /dev/null; do
  echo "$(date '+%a %H:%M') weighted counts still streaming - waiting 10 min"; sleep 600; done
W=../../../csv/weighted_pairs
for DS in model_e_w model_a_w balibase_e_gap21_w balibase_b_w; do
  F=$("$PY" -c "import re;s=open('run_history.py').read();print(re.search(r'\"$DS\": f\"\{CSV_DIR\}/(.*?)\"',s).group(1))")
  if [ -f "../../../csv/$F" ]; then
    "$PY" run_history.py $DS --seeds $S10 >> logs/n31c_${DS}.log 2>&1 || echo "!! $DS failed"
  else echo "-- $DS: table not built yet (run weighted_pairs/run_weighted.sh first) - skipped"; fi
done
"$PY" paper_metrics.py > logs/n31c_paper_metrics2.log 2>&1
for P in "model_d_subst2pairs_hist model_e_w_hist" "model_d_hist model_e_w_hist" "model_a_hist model_a_w_hist" "model_d_hist model_a_w_hist" \
         "balibase_e_gap21_hist balibase_e_gap21_w_hist" "balibase_b_hist balibase_b_w_hist" "balibase_d_hist balibase_b_w_hist"; do
  set -- $P; [ -d "models/${2}_seed1" ] && { echo "--- $P ---"; "$PY" family_bootstrap.py $P; }
done
echo "=== $(date '+%a %H:%M') all done ==="
