#!/usr/bin/env bash
# Prepares a fresh clone: the model code in model/ already contains our changes (see model/CHANGES.md).
set -euo pipefail
cd "$(dirname "$0")"

# parts 1-2 are written to run from sp_alternative/results_analyzer
cp analysis/01_eda_overlap_aligner/*.py analysis/02_feature_selection/*.py model/sp_alternative/results_analyzer/
# the experiment scripts in merge_feature/ import the model from ./sp_alternative
[ -e sp_alternative ] || ln -s model/sp_alternative sp_alternative
# the saved runs (predictions of every trained model) come with the data, in ../csv/saved_runs
[ -e merge_feature/indel_experiment/models ] || ln -s ../../../csv/saved_runs merge_feature/indel_experiment/models
# some scripts read the original tables from ../the data
[ -e "../the data" ] || [ ! -d "../csv/the data" ] || ln -s "csv/the data" "../the data"

echo
echo "Done."
echo "Python scripts:  export PYTHONPATH=\"$(pwd)/model/sp_alternative:\${PYTHONPATH:-}\""
echo "C++ tool:        cmake -S model/sp_alternative_cpp/sp_alternative_cpp -B build && cmake --build build"
