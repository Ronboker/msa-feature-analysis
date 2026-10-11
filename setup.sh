#!/usr/bin/env bash
# The model of Serok et al. lives in model/ as two git submodules, pinned to the commits used here.
# This script fetches them, applies this project's changes and copies this project's scripts into them.
set -euo pipefail
cd "$(dirname "$0")"

# 1) Python pipeline (features, Model 1 / Model 2)
git submodule update --init model/sp_alternative          # pinned to commit 766a6a6
git -C model/sp_alternative apply --whitespace=nowarn ../../patches/sp_alternative_local_changes.patch
# parts 1-2 are written to run from sp_alternative/results_analyzer
cp analysis/01_feature_importance/*.py analysis/02_feature_reduction/*.py model/sp_alternative/results_analyzer/
# pair-count feature as a plug-in of the Python pipeline
cp analysis/03_pair_count_feature/pipeline_plugins/python/pair_stats.py model/sp_alternative/classes/
cp analysis/03_pair_count_feature/pipeline_plugins/python/test_on_example_data.py model/sp_alternative/
# classes/pair_stats.py imports my_new_feature from the folder that contains sp_alternative
cp analysis/03_pair_count_feature/pair_counts/my_new_feature.py model/

# 2) C++ pipeline (fast feature extraction and d_seq), with the pair-count feature
git submodule update --init model/sp_alternative_cpp      # pinned to commit 13e3c53
git -C model/sp_alternative_cpp apply --whitespace=nowarn ../../patches/sp_alternative_cpp_local_changes.patch
cp -R analysis/03_pair_count_feature/pipeline_plugins/cpp/. model/sp_alternative_cpp/

echo
echo "Done."
echo "Python scripts:  export PYTHONPATH=\"$(pwd)/model/sp_alternative:\${PYTHONPATH:-}\""
echo "C++ tool:        cmake -S model/sp_alternative_cpp/sp_alternative_cpp -B build && cmake --build build"
