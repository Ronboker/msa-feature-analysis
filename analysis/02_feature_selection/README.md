# §4.2 — About half of the features are enough

Feature-reduction / SBFE / elimination scripts (report §4.2).  
After `python setup_project.py` they are copied into `model/sp_alternative/results_analyzer/`.

Report replay: `report_scripts/4.2_backward_elimination/r4_2_backward_elimination.py`.

`boruta_check.py --dataset orthomam|balibase` (not in the report): Boruta on the Model D features, a second
feature-selection test; results in `results/boruta_*`.
