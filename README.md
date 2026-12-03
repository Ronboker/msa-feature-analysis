# What does a deep-learning score of multiple sequence alignment quality rely on?

Ron Boker(1)

Supervisors: Tal Pupko(1), Ksenia Polonsky(1), with Nimrod Serok(1)

1 The Shmunis School of Biomedicine and Cancer Research, George S. Wise Faculty of Life Sciences, Tel Aviv University, Tel Aviv 69978, Israel.

## Description

This repository holds all the code of the project, so that every table and every number of the report can be built
again. The project studies the 153 features of MSA-DL (Serok *et al.* 2026): which features the two models rely on,
whether 231 residue-pair counts can replace the sum-of-pairs (SoP) features, and whether consistency features and
learning within each aligner improve the ranking of alternative MSAs.

The work is structured into five stages:
1. [Building the feature tables](#building-the-feature-tables)
2. [Training the models](#training-the-models)
3. [Scoring the models and the statistical tests](#scoring-the-models-and-the-statistical-tests)
4. [Feature analysis](#feature-analysis)
5. [Reproducing the report](#reproducing-the-report)

The model code (feature extraction, Model 1 and Model 2) is the code of Serok *et al.* 2026, in `model/sp_alternative`
(from [github.com/nimrodSerokTAU/sp_alternative](https://github.com/nimrodSerokTAU/sp_alternative)); every change
made to it is listed in [`model/CHANGES.md`](model/CHANGES.md).

### Installation

```bash
git clone https://github.com/Ronboker/msa-feature-analysis.git
cd msa-feature-analysis
conda env create -f model/sp_alternative/dl_model/environment_uni.yml     # the environment of the lab code
conda activate dl_model_env
pip install -r requirements.txt
python setup_project.py
export PYTHONPATH="$(pwd)/model/sp_alternative:$PYTHONPATH"
```

The data is not in git. It is one folder, `csv/`, placed **next to** this repository (`LAB1/csv/` and
`LAB1/msa-feature-analysis/`); `setup_project.py` makes the links the scripts use. `data/samples/` has small samples of every
table, and [`data/README.md`](data/README.md) lists every table. Access to the full data: contact the author.

### What needs more than this repository

Every result of the report can be reproduced from the repository and the `csv/` folder, with these exceptions:

| Step | Needs | Files |
|---|---|---|
| Building the pair-count and consistency features from the MSA files (steps 1, 9, 10 of `data/build_all_tables.py`) | the alternative MSA files of Serok *et al.* on the lab server (TAU VPN) | `data/README.md` |
| PCoA / PERMANOVA of the alternative MSAs, recomputed (report 3.5, Fig. 8) | the MSA files on the lab server (`--rerun`); the summary and figures are re-made from the saved rows without it | `report_scripts/4.1_exploratory_data_analysis/r4_1_4_pcoa_permanova.py` |
| Backward elimination on 5 seeds and per aligner (22 runs x 5 seeds) | the university's computing server | `analysis/02_feature_selection/cluster_sbfe/README.md` |
| Training the networks again (`--retrain`) | hours per model; without it every report script uses the saved runs in `csv/saved_runs/` (minutes) | `report_scripts/INDEX.md` |
| The C++ feature tool of Serok *et al.* | CMake and a C++17 compiler | `model/sp_alternative_cpp/` |

### Building the feature tables

All feature tables are built from the two original tables of Serok *et al.* (`csv/the data/orthomam_features_w_aligner_090426.csv`,
545,700 simulated MSAs of 340 MSA-batches, and `csv/the data/balibase_features_w_aligner_090426.csv`, 471,573 empirical
MSAs of 294 MSA-batches) and from the new features of this project:

- **231 pair counts** (`analysis/04_pair_counts/my_new_feature.py`): for each MSA, the number of times each pair of
  symbols (20 amino acids and the gap) is aligned, over all pairs of sequences and all columns.
- **3 consistency scores** (`analysis/05_consistency/consistency_scores.py`): agreement of each MSA with the other
  alternative MSAs of the same aligner (`cons_respair` = the GUIDANCE residue-pair score, `cons_respair_gap`, `cons_column`).

#### Running

To build every table, in order, run `data/build_all_tables.py`. Each of its 11 steps is one function, and
[`data/README.md`](data/README.md) lists the table(s) each step writes and the script it calls.
Steps 1, 9 and 10 read the alternative MSAs from the lab server; their outputs come with the data, so by default they
are skipped.

#### Example

```bash
python data/build_all_tables.py                 # steps 2-8 and 11
python data/build_all_tables.py --steps 3 5     # only steps 3 and 5
python data/build_all_tables.py --all           # all 11 steps (needs the lab server)
```

#### Arguments

1. `--steps`: the steps to run (default: all steps that do not need the server).
2. `--all`: also run the server steps 1, 9 and 10.

The feature sets (names used in the report):

| Name | Features | Table |
|---|---|---|
| D | the 153 original features (155 on BAliBASE, with the 2 FoldMason structure scores) | `Model_D.csv` |
| E | D without the 12 substitution-only SoP, plus the 231 pair counts | `replace_unweighted_sop/Model_D_subst2pairs.csv` |
| D-NoSubSoP, E-NoGapSoP | D without the 12 substitution SoP; E without the 4 gap-only SoP | `replace_unweighted_sop/`, `replace_unw16_sop/` |
| A, B, C | no SoP but the 4 gap-only + 231 pairs; A with only the 21 gap pairs; no SoP + 231 pairs | `Model_A.csv`, `Model_B.csv`, `Model_C.csv` |
| + cons | + the 3 consistency scores | `consistency/`, `balibase/*_cons.csv` |
| BAliBASE sets | the same sets on the empirical data; `_noguid` = without the 2 structure scores | `balibase/` |

### Training the models

Model 1 and Model 2 are trained with the lab code; `merge_feature/indel_experiment/run_history.py` trains one feature
table over several seeds (each seed = a different split of the MSA-batches into train/test) and saves the test
predictions and the train/validation/test scores of every run.

#### Running

`run_history.py <name>` trains the table `<name>` (the names are listed in `DATASETS` and `VARIANTS` at the top of the
script). Every training writes `models/<tag>_seed<seed>/` (predictions) and `results/<tag>.json`; seeds that are done
are skipped, so a run can be stopped and started again. Run one training at a time.

#### Example

```bash
cd merge_feature/indel_experiment
python run_history.py model_d --seeds 12345,1,2,3,4,5,6,7,8,9                          # Model 2, feature set D
python run_history.py model_d_subst2pairs --seeds 12345,1,2,3,4,5,6,7,8,9              # Model 2, E
python run_history.py model_e_pairseq --config model1 --seeds 12345,1,2,3,4,5,6,7,8,9  # Model 1, E / C(N,2)
python run_history.py model_d_cons --within-aligner --aligner baliphy --seeds 12345,1,2 # one model for BAli-Phy
python run_history.py model_d --quick                                                  # test that it runs
```

#### Arguments

1. `<name>`: the feature table (`DATASETS`) or a variant of it (`VARIANTS`: e.g. `model_e_learned`, `model_e_pairnorm`,
   `model_e_pairseq`, `model_e_pairlen` = E with the pair counts divided by all pairs, by C(N,2), by the MSA length).
2. `--seeds`: the split seeds (the report uses 12345 and 1-9).
3. `--config`: `model2` (default; rank scaling within each MSA-batch, Model 2 loss) or `model1` (standard scaling, MSE).
4. `--within-aligner`: rank and batch within one aligner of each MSA-batch (report 4.6, step 1).
5. `--aligner X`: train and test on aligner X's MSAs only (`mafft`, `prank`, `muscle`, `baliphy`; step 2).
6. `--aligner-onehot`: with `--within-aligner`, add four aligner 0/1 columns.
7. `--loss L`: a ranking loss of the lab's `losses.py` instead of the Model 2 loss (step 4); `--mix-rank W` adds W × weighted RankNet.
8. `--tuned` / `--hp-file F`: hyper-parameters found by Optuna (`run_optuna.py`).
9. `--frac F`: train on a fraction F of the training MSA-batches (learning curve).
10. `--quick`: 3 epochs and one seed, separate files, only to test the script.

`run_fair.py` (the earlier 5-seed runs), `run_rf.py` (random forest) and `run_optuna.py` (Optuna) work the same way;
`analysis/04_pair_counts/indel_experiment/run_batch.py list` lists the trainings of the report.

### Scoring the models and the statistical tests

`merge_feature/indel_experiment/paper_metrics.py` scores every trained run with the measures of Serok *et al.*: in each
test MSA-batch, whether the MSA chosen by the model is closer to the reference than the MSA chosen by SoP (success
rate), the d_seq of the chosen MSA, and the within-MSA-batch Pearson. It writes one file per run and seed,
`results/paper_metrics/per_batch_<tag>_seed<seed>.csv`, which all later tests read.

#### Example

```bash
cd merge_feature/indel_experiment
python paper_metrics.py                                           # score every run
python paper_metrics.py --compare model_d_hist model_d_cons_hist  # paired t-test over the common seeds
python family_bootstrap.py model_d_hist model_d_subst2pairs_hist  # 95% CI by resampling test MSA-batches
python equivalence_tests.py                                       # TOST equivalence tests
python within_aligner_compare.py model_d_hist model_d_wa_hist     # ranking within each aligner
cd ../../report_scripts/pvalues
python combine_fdr.py                                             # P and q (Benjamini-Hochberg) of all 286 tests
python head2head.py                                               # Table 3: X closer / Y closer / X - Y [95% CI]
```

#### Arguments

1. `paper_metrics.py --compare BASE NEW`: paired comparison of two runs over their common seeds.
2. `family_bootstrap.py BASE NEW`, `within_aligner_compare.py BASE NEW`: the two run tags to compare.

### Feature analysis

| Analysis | Report | Code |
|---|---|---|
| Feature correlations and clusters | 4.1 | `merge_feature/indel_experiment/cluster_check/cluster_check.py`, `analysis/01_eda_overlap_aligner/` |
| Role of the aligner (η², PERMANOVA, sign flips) | 4.1.3 | `analysis/06_within_aligner/aligner_analysis.py`, `within_aligner_features.py` |
| Backward elimination with retraining (Fig. 8), validation on 5 splits, retained features (Table S2) | 4.2 | `analysis/02_feature_selection/sequential_elimination_full.py`, `validate_feature_sets.py`, `retained_features.py` |
| Backward elimination on 5 seeds and per aligner (lab cluster) | 4.2 | `analysis/02_feature_selection/cluster_sbfe/` (its own README) |
| Ridge / LASSO, learned substitution matrix, forward selection | 4.3 | `analysis/03_linear_models/` |
| Boruta, PCA | – | `analysis/02_feature_selection/boruta_check.py`, `analysis/01_eda_overlap_aligner/pca_check.py` |
| Gap enrichment in the reference alignments | 4.4.5 | `merge_feature/indel_experiment/gap_enrichment_reference.py` |
| Within-aligner steps and the two-stage pipeline | 4.6 | `analysis/06_within_aligner/` |

`analysis/` is ordered like the report; each folder has a README.

### Reproducing the report

Every result of the report has one file in `report_scripts/`, named after its section; [`report_scripts/INDEX.md`](report_scripts/INDEX.md)
lists the result, the file and the scripts it calls. The folder names follow the section numbers of the first draft (4.1-4.6);
the table at the top of INDEX.md maps them to the sections, figures and tables of the submitted report (3.1-3.7). By default a file re-runs the analysis from the saved runs
(`csv/saved_runs/`, minutes); with `--retrain` it first repeats the trainings behind the result (hours).

#### Example

```bash
python report_scripts/4.4_pair_counts/r4_4_1_sim_E_vs_D.py              # from the saved runs
python report_scripts/4.4_pair_counts/r4_4_1_sim_E_vs_D.py --retrain    # train again
python report_scripts/figures_all.py                                    # all figures
```

## Layout

```
msa-feature-analysis/
├── setup_project.py
├── data/                  # build_all_tables.py, builders/, samples/, README (every table)
├── model/                 # Serok et al. 2026 + our changes (model/CHANGES.md)
├── analysis/              # report 4.1 -> 4.6
├── merge_feature/         # trainings and tests (indel_experiment/), BAliBASE pairs, earlier experiments
├── report_scripts/        # one file per report result (INDEX.md), pvalues/, figures/
└── results/ , figures/
```

`merge_feature/ron_feature_experiment*`, `no_sop_experiment`, `gnn_poc`, `weighted_pairs` and `gappos` are earlier
experiments that are not part of the report (except `ron_feature_experiment_full/prepare_comparison_datasets.py`,
step 2 of the tables).

## Model and license

MSA-DL and its datasets are from Serok, Polonsky, Ashkenazy, Mayrose, Thorne and Pupko; the code in `model/` keeps its
original terms. This project's analyses, pair-count and consistency features, results and figures are [MIT](LICENSE).

> Serok N., Polonsky K., Ashkenazy H., Mayrose I., Thorne J.L., Pupko T. (2026)
> A deep learning–based score to evaluate multiple sequence alignments.
> *Mol. Biol. Evol.* 43:msag173. https://doi.org/10.1093/molbev/msag173

More papers: [`REFERENCES.md`](REFERENCES.md).
