#!/bin/bash
# Model D (merged minus the 231 pairs) on both configs x 5 seeds, then the full analysis.
cd "$(dirname "$0")"
mkdir -p logs
python run_fair.py model_d --config model2 --n 5 > logs/model_d.log 2>&1 && echo "model_d model2 done" || echo "model_d model2 FAILED"
python run_fair.py model_d --config model1 --n 5 > logs/model_d_model1.log 2>&1 && echo "model_d model1 done" || echo "model_d model1 FAILED"
python analyze_fair.py > logs/analyze_final.log 2>&1 && echo "analysis done" || echo "analysis FAILED"
python paired_tests.py > logs/paired_tests.log 2>&1 && echo "paired tests done" || echo "paired tests FAILED"
echo ALL DONE
