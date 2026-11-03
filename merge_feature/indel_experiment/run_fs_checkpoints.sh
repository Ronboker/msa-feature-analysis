#!/bin/bash
# Network check of the Ridge forward-selection order: first 10/20/40/60 features (of all 384), 5 seeds each.
# Compare with model_d (153 features, 0.9511) and merged_features (384, 0.9489).
# Run with:  conda activate dl_model_env ;  caffeinate -i bash run_fs_checkpoints.sh
cd "$(dirname "$0")"; mkdir -p logs
for k in 10 20 40 60; do
    python run_fair.py model_fs_top$k --config model2 --n 5 > logs/model_fs_top$k.log 2>&1 \
        && echo "top$k done" || echo "top$k FAILED (see logs/model_fs_top$k.log)"
done
for n in model_d merged_features model_fs_top10 model_fs_top20 model_fs_top40 model_fs_top60; do
    python -c "import json,sys;s=json.load(open('results/${n}_fair.json'))['summary'];print(f'{\"$n\":18s} pearson {s[\"pearson_r\"][\"mean\"]:.4f}±{s[\"pearson_r\"][\"std\"]:.4f}  top50 {s[\"top50_percentage\"][\"mean\"]:.1f}±{s[\"top50_percentage\"][\"std\"]:.1f}')" 2>/dev/null || echo "$n missing"
done
