# Word tables of the report

## Description

Builds the Word (.docx) tables of the report from the saved results, with python-docx (`pip install python-docx`).
Shared code: `docx_util.py` (page, caption, bordered table), `feature_groups.py` (the feature groups of Table S1).

| Table | Script | Reads |
|---|---|---|
| Table 3 (all columns + head-to-head) | `table3/make_table3_word.py` | `../pvalues/head2head_table3.csv`, `table3/t3_existing.tsv` |
| Table S1 (features by group) | `make_table_s1_word.py` | `feature_groups.py` |
| Table S2a/b (features retained by backward elimination) | `make_table_s2_word.py` | `results/02_feature_selection/sbfe_full/seed_1234/*/retained_*.txt` |

## Running

```bash
cd report_scripts/tables
python ../pvalues/head2head.py                      # head-to-head columns of Table 3 -> ../pvalues/head2head_table3.csv
python ../../analysis/02_feature_selection/retained_features.py   # retained feature lists (Table S2)
python make_table_s1_word.py --check-table ../../../csv/Model_D.csv
python make_table_s2_word.py
cd table3 && python make_table3_word.py
```

## Arguments

1. `make_table_s1_word.py --check-table PATH`: also check that every feature name is a column of this table; `--out`.
2. `make_table_s2_word.py --sim-k 73 --emp-k 59`: the numbers of features of the two retained sets; `--out`.
3. `table3/make_table3_word.py --out`: output file name.
