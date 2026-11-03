# §4.3 — Linear models (Ridge / LASSO)

Report scripts and saved outputs for the learned substitution matrix, LASSO path, and related checks.

Main entry points:

- `ridge_matrix.py` — Ridge learned weights vs BLOSUM62 / identity
- `lasso_matrix.py` — LASSO sparsity path
- `ridge_common.py` — shared data load, demeaning and folds
- `ridge_path.py`, `aa_groups_test.py` — related Ridge checks
- `compare_AD.py`, `compare_AD_weights.py` — linear A vs D
- `forward_selection/` — forward-selection feature orders

Report replay: `report_scripts/4.3_linear_models/`.
