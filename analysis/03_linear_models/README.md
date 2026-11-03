# §4.3 — Linear models (Ridge / LASSO)

Report scripts and saved outputs for the learned substitution matrix, LASSO path, and related checks.

Main entry points:

- `ridge_matrix.py` — Ridge learned weights vs BLOSUM62 / identity
- `lasso_matrix.py` — LASSO sparsity path
- `ridge_common.py` — shared data load, demeaning and folds
- `ridge_path.py`, `aa_groups_test.py` — related Ridge checks
- `compare_AD.py`, `compare_AD_weights.py` — linear A vs D
- `forward_selection/` — greedy forward selection with Ridge (the heuristic run of the features, report 4.2):
  `fs_prep.py` (fold matrices, `fs_stats.npz`) → `fs_run.py all|A` (feature order and test Spearman) →
  `fs_make_csvs.py` (the tables `csv/forward_selection/Model_fs_top{10,20,40,60}.csv` for Model 2);
  `replace_subst_linear.py` checks whether pairs replace the 12 substitution SoP features

Report replay: `report_scripts/4.3_linear_models/`.
