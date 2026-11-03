#!/bin/bash
# Thin wrapper (analysis mirror). Prefer merge_feature/indel_experiment for report runs.
cd "$(dirname "$0")"
if command -v python >/dev/null 2>&1; then PY=python
elif command -v python3 >/dev/null 2>&1; then PY=python3
else echo "python not found"; exit 1; fi
exec "$PY" run_batch.py model_d "$@"
