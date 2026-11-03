#!/bin/bash
# BAliBASE: Ron's 231 pair counts (+ consistency scores) for all 294 families, streamed read-only from the server.
# Waits for the consistency pilot (both use the server connection), quick test on 1 family, then all; resumable.
# Not a training -> can run during the night trainings. Needs VPN + SSH master. Then builds the new CSVs.
cd "$(dirname "$0")"
# (pilot finished 23 Oct - no wait needed; can run in parallel with consistency_pilot.py --all)
echo "=== $(date '+%H:%M') quick test (1 family) ==="
python stream_pairs_balibase.py --families BBA0106 || { echo "!! quick test failed - is the SSH master open?"; exit 1; }
echo "=== $(date '+%H:%M') all 294 families ==="
for try in 1 2 3; do
  python stream_pairs_balibase.py && break
  echo "!! stream stopped (try $try) - waiting 10 min and resuming"; sleep 600
done
echo "=== $(date '+%H:%M') build csv/balibase/BAliBASE_Merged.csv + BAliBASE_Model_E.csv ==="
python build_balibase_csvs.py
echo "=== $(date '+%H:%M') all done ==="
