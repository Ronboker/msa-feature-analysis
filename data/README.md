# Data

## `samples/` - small samples included in this repository

1,000 alternative MSAs from 10 OrthoMaM families (100 MSAs per family, random seed 0), and 1,000 MSAs from 10 BAliBASE families. All OrthoMaM files contain exactly the same MSAs (same `code1`, `code`), so the feature sets can be compared row by row. The samples show the format of every table and let the scripts run end to end in seconds; results computed on them are **not** the results reported for the project, which use the full data.

| File | Rows x columns | Content |
|---|---|---|
| `merged_features_ordered.csv` | 1,000 x 390 | OrthoMaM: 153 features + 231 pair counts + ids and labels |
| `orthomam_first_model.csv` | 1,000 x 159 | OrthoMaM: the original 153 features |
| `Model_A.csv` | 1,000 x 306 | 65 base + 4 indel SoP columns + 231 pair counts |
| `Model_B.csv` | 1,000 x 96 | 65 base + 4 indel SoP columns + 21 gap pairs |
| `Model_C.csv` | 1,000 x 302 | 65 base + 231 pair counts (no SoP) |
| `Model_D.csv` | 1,000 x 159 | 65 base + all 88 SoP columns (the original 153 features) |
| `balibase_features_sample.csv` | 1,000 x 161 | BAliBASE: 155 features + ids and labels |

Ids: `code1` = family, `code` = alternative MSA. Label: `dseq_from_true` (distance from the true/reference MSA; lower = better).

## Full data (not in the repository)

The full tables are 0.3-1.1 GB each (about 6 GB in total). The original feature tables come from the `sp_alternative` pipeline of Serok et al. (OrthoMaM v12 and BAliBASE); the pair counts were computed with `model/my_new_feature.py` (also at `analysis/04_pair_counts/my_new_feature.py`). The scripts expect a `csv/` folder **next to** the repository folder (`LAB1/csv`, with a link `LAB1/the data -> csv/the data`):

- `the data/orthomam_features_w_aligner_090426.csv` (545,700 rows), `the data/balibase_features_w_aligner_090426.csv` (471,573 rows): the original tables
- `merged_features_ordered.csv` (544,637 rows): OrthoMaM features joined with the pair counts
- `orthomam_first_model.csv`, `Model_A.csv`, `Model_B.csv`, `Model_C.csv`: written by `merge_feature/indel_experiment/export_full_csvs.py` (with `build_model_datasets.py`). `Model_D.csv` is a copy of `orthomam_first_model.csv`.
- `Model_B_total.csv` and `balibase/BAliBASE_Model_B_total.csv`: `build_b_total.py`
- `balibase/`: the BAliBASE pair counts (`merge_feature/pairs_balibase/build_balibase_csvs.py`) and every empirical feature set (`merge_feature/indel_experiment/build_balibase_tables.py`)
- `forward_selection/Model_fs_top{10,20,40,60}.csv`: the first K features of the Ridge forward selection (`analysis/03_linear_models/forward_selection/fs_make_csvs.py`)
- `consistency/`: the tables with the consistency scores (`analysis/05_consistency/build_consistency_csv.py`)
- `saved_runs/`: one folder per trained model and seed (e.g. `model_d_hist_seed1/`) with its test predictions, written by
  `run_history.py` / `run_fair.py`. `setup.sh` links it as `merge_feature/indel_experiment/models`, where the trainings
  write and the analysis scripts read.
- `balibase_reference/`: the BAliBASE reference alignments (`RV100/`, `bb3_release/`, XML), read by
  `merge_feature/indel_experiment/gap_enrichment_reference.py`

Access to the full data: contact the author.
