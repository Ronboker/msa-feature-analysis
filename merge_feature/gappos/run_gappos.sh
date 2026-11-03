#!/bin/bash
# 1) read the raw OrthoMaM MSAs from the server (READ-ONLY, same rsync as the GNN run) and compute 14
#    gap-position features per MSA on the Mac  -> csv/gap_position/Model_D_gappos.csv
# 2) when no other training is running: Model D + gap-position, 5 seeds, compared with Model D.
# Before: VPN on + persistent connection open (ssh -fN ... see below).
#   conda activate dl_model_env ; caffeinate -i bash run_gappos.sh
cd "$(dirname "$0")"
CM='ssh -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il'
OUT=../../../csv/gap_position/Model_D_gappos.csv
if [ ! -e "$OUT" ]; then
  $CM -O check 2>/dev/null || { echo "No open server connection. First run (enter password once):"; echo "  ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il"; exit 1; }
  python stream_gappos_from_server.py --families 23410,10077 || { echo "TEST FAILED - stopping"; exit 1; }
  for i in $(seq 1 30); do
    python stream_gappos_from_server.py && break
    $CM -O check 2>/dev/null || echo "$(date) server connection is gone (VPN?) - reopen it and rerun"
    echo "$(date) attempt $i stopped - retrying in 5 min"; sleep 300
  done
  [ -e "$OUT" ] || { echo "table not built - rerun later (resumes)"; exit 1; }
  echo "$(date) gap-position table ready - you can now close the server connection:"
  echo "  ssh -O exit -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il"
fi
cd ../indel_experiment
while pgrep -f "run_fair.py|run_replace_all_10seeds" >/dev/null; do sleep 60; done      # don't train in parallel with another run
echo "$(date) training model_d_gappos (5 seeds)"
python run_fair.py model_d_gappos --config model2 > logs/model_d_gappos.log 2>&1 || { echo "FAILED - see logs/model_d_gappos.log"; exit 1; }
python compare_10seeds.py model_d model_d_gappos
