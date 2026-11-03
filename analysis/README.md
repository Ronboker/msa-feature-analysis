# Analysis folders — ordered like the report (§4)

| Folder | Report section | What it is |
|---|---|---|
| `01_eda_overlap_aligner/` | §4.1 | Feature overlap, clusters, aligner role (importance / correlation / clustering scripts) |
| `02_feature_selection/` | §4.2 | How many features are enough (SBFE / reduction) |
| `03_linear_models/` | §4.3 | Ridge / LASSO scripts + outputs (`ridge_matrix/` is a symlink here) |
| `04_pair_counts/` | §4.4 + §3.2.2 | **Your feature:** 231 residue-pair counts + plugins |
| `05_consistency/` | §4.5 + §3.2.3 | **Your feature:** `cons_respair`, `cons_respair_gap`, `cons_column` |
| `06_within_aligner/` | §4.6 | Within-aligner compare / two-stage pipeline scripts (trainers stay in `merge_feature/indel_experiment/`) |

Replay every report number from `../report_scripts/INDEX.md`.  
Heavy trainings stay under `../merge_feature/indel_experiment/` (`python run_batch.py list`).
