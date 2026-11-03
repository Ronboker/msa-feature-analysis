#!/bin/bash
# Start now (instead of waiting for the nights): checks 1-3 (run_night_25oct.sh), check 4 (run_night_26oct.sh),
# BAliBASE replication (run_night_27oct.sh) - one after the other, ONE training at a time.
# Run with:  nohup bash run_all_now.sh > logs/run_all_now.log 2>&1 &
cd "$(dirname "$0")/.."
mkdir -p logs
echo "=== $(date '+%a %H:%M') start ==="
bash archive_night_runs/run_night_25oct.sh > logs/run_night_25oct.log 2>&1; echo "$(date '+%a %H:%M') night25 script done"
bash archive_night_runs/run_night_26oct.sh > logs/run_night_26oct.log 2>&1; echo "$(date '+%a %H:%M') night26 script done"
bash archive_night_runs/run_night_27oct.sh > logs/run_night_27oct.log 2>&1; echo "$(date '+%a %H:%M') night27 script done"
echo "=== $(date '+%a %H:%M') all done ==="
