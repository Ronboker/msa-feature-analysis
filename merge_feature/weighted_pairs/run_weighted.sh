#!/bin/bash
# Weighted pair counts for all MSAs, READ-ONLY streaming from the lab server (not a training: can run during trainings).
# Needs TAU VPN + the SSH master:
#   ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il
# Run with:  nohup bash run_weighted.sh > run_weighted.log 2>&1 &
cd "$(dirname "$0")"
PY=/opt/homebrew/Caskroom/miniforge/base/envs/dl_model_env/bin/python
"$PY" stream_weighted_pairs.py --selftest || exit 1
for DS in balibase orthomam; do
  echo "=== $(date '+%H:%M') $DS: quick test then all families ==="
  for try in 1 2 3; do
    "$PY" stream_weighted_pairs.py --dataset $DS && break
    echo "!! stopped (try $try) - waiting 10 min and resuming"; sleep 600
  done
  "$PY" build_weighted_csvs.py $DS
done
echo "=== $(date '+%H:%M') all done ==="
