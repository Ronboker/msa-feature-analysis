#!/usr/bin/env bash
# Prepare the repo so experiments can run.
# Python model code: use sp_alternative_fixed/ (Nimrod's code + our few bug fixes already in it).
# C++ tool (optional, only if you rebuild features): fetch Nimrod's C++ repo and add the pair-count plugin.
set -euo pipefail
cd "$(dirname "$0")"

# Name the scripts expect: ./sp_alternative -> fixed tree
ln -sfn sp_alternative_fixed sp_alternative

# Copy our analysis scripts + pair-count plug-in into that tree
# analysis/ numbering follows report §4 (see analysis/README.md)
cp analysis/01_eda_overlap_aligner/*.py analysis/02_feature_selection/*.py sp_alternative_fixed/results_analyzer/
cp analysis/04_pair_counts/pipeline_plugins/python/pair_stats.py sp_alternative_fixed/classes/
cp analysis/04_pair_counts/pipeline_plugins/python/test_on_example_data.py sp_alternative_fixed/
cp analysis/04_pair_counts/pair_counts/my_new_feature.py .

# Optional: C++ feature tool (skip with SKIP_CPP=1)
if [[ "${SKIP_CPP:-0}" != "1" ]]; then
  git submodule update --init model/sp_alternative_cpp
  git -C model/sp_alternative_cpp apply --whitespace=nowarn ../../patches/sp_alternative_cpp_local_changes.patch || true
  cp -R analysis/04_pair_counts/pipeline_plugins/cpp/. model/sp_alternative_cpp/
fi

echo
echo "Done."
echo "Python:  export PYTHONPATH=\"$(pwd)/sp_alternative_fixed:\${PYTHONPATH:-}\""
echo "         (or use ./sp_alternative — same folder via symlink)"
echo "Report:  cd merge_feature/indel_experiment && python run_batch.py list"
if [[ "${SKIP_CPP:-0}" != "1" ]]; then
  echo "C++:     cmake -S model/sp_alternative_cpp/sp_alternative_cpp -B build && cmake --build build"
fi
