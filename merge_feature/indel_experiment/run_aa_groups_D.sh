#!/bin/bash
# Do amino-acid group features add anything ON TOP of the SoP features? Model D + groups vs Model D.
# Same seeds + family split as the earlier fair runs (Model 2 config, 5 seeds).
# Run with:  conda activate dl_model_env ;  caffeinate -i bash run_aa_groups_D.sh
cd "$(dirname "$0")"
mkdir -p logs
for name in model_d_hp model_d_dayhoff; do
    python run_fair.py "$name" --config model2 --n 5 > "logs/$name.log" 2>&1 \
        && echo "$name done" || echo "$name FAILED (see logs/$name.log)"
done
python compare_clustered_A.py
