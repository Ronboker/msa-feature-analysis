# §4.1 — Exploratory: overlap, clusters, aligner

Scripts for feature correlations / clustering / importance views used around report §4.1  
(and related lab checks). After `python setup_project.py` they are also copied into  
`model/sp_alternative/results_analyzer/`.

Report replay: `report_scripts/4.1_exploratory_data_analysis/`.

`pca_check.py --dataset orthomam|balibase` (not in the report): PCA of the Model D features, components needed
for 80/90/95% of the variance, and Ridge on the first k components; results in `results/pca_*`.
