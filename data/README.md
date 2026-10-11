# Data

## `samples/` - small samples included in this repository

1,000 alternative MSAs from 10 OrthoMaM families (100 MSAs per family, random seed 0), and 1,000 MSAs from
10 BAliBASE families. All OrthoMaM files contain exactly the same MSAs (same `code1`, `code`), so the feature sets
can be compared row by row. The samples show the format of every table and let the scripts run end to end in
seconds; results computed on them are **not** the results reported for the project, which use the full data.

| File | Rows x columns | Content |
|---|---|---|
| `merged_features_ordered.csv` | 1,000 x 390 | OrthoMaM: 153 features + 231 pair counts + ids and labels |
| `orthomam_first_model.csv` | 1,000 x 159 | OrthoMaM: the original 153 features |
| `Model_A.csv` | 1,000 x 306 | 65 base + 4 indel SoP columns + 231 pair counts |
| `Model_B.csv` | 1,000 x 96 | 65 base + 4 indel SoP columns + 21 gap pairs |
| `Model_C.csv` | 1,000 x 302 | 65 base + 231 pair counts (no SoP) |
| `Model_D.csv` | 1,000 x 159 | 65 base + all 88 SoP columns |
| `balibase_features_sample.csv` | 1,000 x 161 | BAliBASE: 155 features + ids and labels |

Ids: `code1` = family, `code` = alternative MSA. Label: `dseq_from_true` (distance from the true/reference MSA; lower = better).

Example (linear models on the sample):

```bash
cd analysis/04_linear_models
python ridge_matrix.py ../../data/samples/merged_features_ordered.csv
```

## Full data (not in the repository)

The full tables are 0.3-1.1 GB each (about 6 GB in total) and exceed GitHub's file-size limit. They are produced by the
`sp_alternative` pipeline from the OrthoMaM v12 and BAliBASE alignments of Serok et al.; the pair counts were computed
with `analysis/03_pair_count_feature/pair_counts/my_new_feature.py`. Put them in `csv/` at the repository root:

- `orthomam_features_w_aligner_090426.csv` (545,700 rows), `balibase_features_w_aligner_090426.csv` (471,573 rows)
- `merged_features_ordered.csv` (544,637 rows): OrthoMaM features joined with the pair counts
- `Model_A.csv` ... `Model_D.csv`, `orthomam_first_model.csv`: built from the merged table with
  `analysis/03_pair_count_feature/indel_experiment/build_model_datasets.py` and `export_full_csvs.py`

Access to the full data: contact the author.
