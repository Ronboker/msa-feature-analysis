#!/bin/bash
# Thin wrapper — same commands as before. See run_batch.py / NIGHT_RUNS.md.
# Always run from indel_experiment (where run_batch.py and results/ live).
cd "$(dirname "$0")/../../merge_feature/indel_experiment"
if command -v python >/dev/null 2>&1; then PY=python
elif command -v python3 >/dev/null 2>&1; then PY=python3
else echo "python not found"; exit 1; fi
exec "$PY" run_batch.py within_aligner "$@"
