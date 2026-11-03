#!/bin/bash
# Night run: waits for the NN training (run_fair.py) to finish, then GNN on OrthoMaM.
# SERVER IS READ-ONLY: the only server access is `rsync server -> Mac` inside stream_gnn_from_server.py
# (no --delete, no --remove-source-files, destination asserted to be a local folder). Nothing is written,
# changed or deleted on the server. All outputs go to gnn_cache/ and csv/ on the Mac.
cd "$(dirname "$0")"
CM='ssh -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il'
$CM -O check 2>/dev/null || { echo "No open server connection. First run (enter password once):"; echo "  ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il"; exit 1; }
echo "server connection OK - waiting for the NN training to finish"
while pgrep -f run_fair.py >/dev/null; do sleep 60; done
echo "$(date) NN done - starting GNN test (2 families)"
python stream_gnn_from_server.py --tag orthomam --families 131540,10077 || { echo "TEST FAILED - stopping"; exit 1; }
for i in $(seq 1 30); do
  python stream_gnn_from_server.py --tag orthomam && { echo "$(date) GNN finished"; exit 0; }
  $CM -O check 2>/dev/null || echo "$(date) server connection is gone (VPN/network) - it needs the password again, retries will fail until you reopen it"
  echo "$(date) attempt $i stopped - retrying in 5 min"; sleep 300
done
echo "gave up after 30 attempts - rerun later, it resumes"
