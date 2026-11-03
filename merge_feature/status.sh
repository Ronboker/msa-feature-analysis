#!/bin/bash
# Quick status of everything running / scheduled (read-only: only looks at processes and log tails).
# Usage (Mac Terminal):  bash ~/Desktop/"Computer science"/cs-programs/lab/LAB1/merge_feature/status.sh
cd "$(dirname "$0")"
echo "######## $(date '+%d.%m %H:%M') ########"
echo "== running now (python / scripts) =="
ps aux | grep -E "run_history.py|run_rf.py|consistency_pilot.py|stream_pairs_balibase.py|paper_metrics.py|family_bootstrap.py" | grep -v grep \
  | sed -E 's/.*(python[^ ]* )//' | cut -c1-110
echo "== waiting / scheduled shell scripts =="
ps aux | grep -E "run_confirm_learned|run_learned231|run_within_aligner_2|run_after_night|run_pairs_balibase" | grep -v grep \
  | grep -o -E "run_[a-z0-9_]+\.sh" | sort -u
show() { echo "-- $1"; [ -f "$1" ] && grep -v -E "waiting|warn|Warning|super\(\)" "$1" | tail -${2:-3} || echo "   (no log yet)"; }
echo "== training logs (indel_experiment/logs) =="
show indel_experiment/logs/run_confirm_learned.log 4
show indel_experiment/logs/run_learned231.log 3
show indel_experiment/logs/run_within_aligner_2.log 3
show indel_experiment/logs/run_after_night.log 2
echo "== server streaming (read-only) =="
show consistency/full_orthomam.log 2
show pairs_balibase/run_pairs_balibase.log 2
echo "== sleep setting =="; pmset -g 2>/dev/null | grep -i sleepdisabled
