# What does a deep-learning MSA quality score rely on?

Code, result tables and figures for the lab project of Ron Boker (Tel Aviv University, 2026; supervisors Prof. Tal Pupko
and Ksenia Polonsky, with Nimrod Serok).

The project studies MSA-DL, the deep-learning score for multiple sequence alignments of Serok *et al.* (2026,
*Mol. Biol. Evol.*, [doi:10.1093/molbev/msag173](https://doi.org/10.1093/molbev/msag173)). MSA-DL describes every
alternative MSA with 153 hand-crafted features and has two models: Model 1 predicts the distance d_seq of an MSA from the
true MSA, Model 2 ranks the MSAs inside a family. We asked which of the 153 features the models really use, whether
simpler features can replace the sum-of-pairs (SoP) scores, and how the ranking inside one aligner can be improved.

## The research in order

Data: simulated OrthoMaM families (340 families, about 545k MSAs, true alignment known) and empirical BAliBASE families
(294 families, about 471k MSAs, structure-based reference alignment). Each family has alternative MSAs from four aligners
(MAFFT, PRANK, Muscle, BAli-Phy). Families are split 64:16:20 into train, validation and test, so no family is in two parts.

| Report section | Question | Scripts (`report_scripts/`) | Main code |
|---|---|---|---|
| 3.1 Data | The feature tables and how they were built | - | `data/README.md`, `merge_feature/indel_experiment/build_*.py`, `merge_feature/pairs_balibase/` |
| 3.2 Features, 3.4.1 Models | The original features, the 231 pair counts, Model 1 / Model 2 | - | `model/` (see `model/CHANGES.md`) |
| 4.1 | How are the 153 features related? Correlation clustering (d = 1 - \|r\|, cut at 0.3), how much the aligner explains (eta squared), features whose sign changes between aligners | `4.1_exploratory_data_analysis/` | `analysis/01_eda_overlap_aligner/`, `merge_feature/indel_experiment/cluster_check/`, `aligner_analysis.py`, `within_aligner_features.py` |
| 4.2 | How many features are needed? Backward elimination with retraining | `4.2_backward_elimination/` | `analysis/02_feature_selection/sequential_elimination_full.py` |
| 4.3 | What do the 210 amino-acid pair counts encode? Ridge / LASSO learned substitution matrix vs BLOSUM62; overfitting checks (Optuna, learning curve, random forest) | `4.3_linear_models/` | `ridge_matrix/` (copy in `analysis/03_linear_models/`), `run_optuna.py`, `learning_curve.py`, `run_rf.py` |
| 4.4 | Can 231 residue-pair counts replace the SoP features? Feature sets A-E on simulated and empirical data; do gaps facing core residues mark a bad MSA? | `4.4_pair_counts/` | `analysis/04_pair_counts/`, `run_fair.py`, `run_history.py`, `build_balibase_tables.py`, `gap_*.py`, `ridge_b_vs_btotal.py` |
| 4.5 | Does a GUIDANCE-like consistency score (agreement with the other alternative MSAs) help? | `4.5_consistency/` | `analysis/05_consistency/` |
| 4.6 | Better ranking inside one aligner: within-aligner training, one model per aligner, ranking losses, and a two-stage pipeline (Model 2 picks the aligner, the aligner's model picks the MSA) | `4.6_within_aligner/` | `run_history.py --within-aligner`, `two_part_pick_al.py` (see `analysis/06_within_aligner/`) |
| Table 7, Figures 1-11 | Each model's own values; all figures | `table7_model_values.py`, `figures_all.py` | `report_scripts/figures/` |

The folders in `analysis/` and `results/` are numbered in the same order, 01 = 4.1 to 06 = 4.6 (see `analysis/README.md`).

Every model comparison uses the same family split and 10 seeds, and is tested three ways: a paired t-test over seeds
(`compare_10seeds.py`), a family bootstrap with 2,000 resamples (`family_bootstrap.py`) and, for "no difference" claims,
a TOST equivalence test (`equivalence_tests.py`). `paper_metrics.py` scores every run with the measures of the paper
(the "success rate" = % of MSA-batches where the model's pick is closer to the true MSA than the SoP pick).

## Repository layout

```
msa-feature-analysis/
├── README.md, REFERENCES.md, LICENSE, requirements.txt
├── setup.sh                      # copies parts 1-2 into the model code and makes the sp_alternative link
├── model/                        # the code of Serok et al. with our fixes and additions (see model/CHANGES.md)
│   ├── sp_alternative/           #   Python: features, Model 1 / Model 2
│   ├── sp_alternative_cpp/       #   C++: fast features and d_seq
│   └── my_new_feature.py         #   the 231 pair-count features (used by both pipelines)
├── report_scripts/               # one script per result of the report - start here (see INDEX.md)
│   ├── 4.1_exploratory_data_analysis/ ... 4.6_within_aligner/   # one folder per report section
│   └── figures/                  #   the scripts that draw the report figures
├── merge_feature/
│   ├── indel_experiment/         # the main experiments: building the tables, trainings, statistics; saved results in results/
│   ├── consistency/              # link to analysis/05_consistency (kept for the older scripts)
│   ├── pairs_balibase/           # pair counts for the BAliBASE MSAs (read from the lab server)
│   ├── gnn_poc/                  # graph neural network proof of concept (exploratory, not in the report)
│   └── ...                       # the first pair-count experiments (ron_feature_experiment*, no_sop_experiment, run_on_*.py)
├── ridge_matrix/                 # Ridge / LASSO learned substitution matrix (report 4.3)
├── analysis/                     # numbered like the report sections (see analysis/README.md)
│   ├── 01_eda_overlap_aligner/   # 4.1: ablation, SHAP, bootstrap and clustering of the pre-trained model
│   ├── 02_feature_selection/     # 4.2: cluster representatives, backward elimination (SBFE), LOFO
│   ├── 03_linear_models/         # 4.3: a copy of the Ridge / LASSO scripts of ridge_matrix/
│   ├── 04_pair_counts/           # 4.4: the pair-count feature, the first A-D runners
│   ├── 05_consistency/           # 4.5: the consistency scores
│   └── 06_within_aligner/        # 4.6: points to merge_feature/indel_experiment/
├── results/                      # result tables of analysis/, same numbering
├── figures/                      # figures of part 01
└── data/                         # small samples of every table (see data/README.md)
```

Scripts in `analysis/01_*` and `analysis/02_*` locate their data relative to `sp_alternative/results_analyzer`;
`setup.sh` copies them there, so run them from `model/sp_alternative/results_analyzer/`.

## Data

The full feature tables (about 6 GB) are not in the repository. The code expects them next to the repository folder:

```
LAB1/
├── msa-feature-analysis/        # this repository
└── csv/                         # the tables
    ├── the data/                #   the original tables of Serok et al.: orthomam_ / balibase_features_w_aligner_090426.csv
    ├── merged_features_ordered.csv, Model_A.csv ... Model_D.csv   # the simulated feature sets
    ├── balibase/                #   the empirical feature sets
    └── consistency/             #   the tables with the consistency scores
```

A link `LAB1/the data -> csv/the data` is also used by some scripts. Small samples of every table are in
`data/samples/`; [data/README.md](data/README.md) says what each table contains and which script builds it.

## Setup

```bash
git clone https://github.com/Ronboker/msa-feature-analysis.git
cd msa-feature-analysis
conda create -n msa-features python=3.10 && conda activate msa-features
pip install -r requirements.txt
./setup.sh                                   # parts 1-2 scripts + the sp_alternative link
export PYTHONPATH="$(pwd)/model/sp_alternative:$PYTHONPATH"
```

## Reproducing the results

Every number in the report has one script in `report_scripts/`, in one folder per report section and named after
its subsection (for example `4.4_pair_counts/r4_4_1_sim_E_vs_D.py`). [report_scripts/INDEX.md](report_scripts/INDEX.md)
lists them with the result each one gives.

```bash
python report_scripts/4.4_pair_counts/r4_4_1_sim_E_vs_D.py              # re-runs the analysis from the saved runs (minutes)
python report_scripts/4.4_pair_counts/r4_4_1_sim_E_vs_D.py --retrain    # also repeats the trainings behind it (hours)
python report_scripts/figures_all.py                                     # re-draws the figures into report_scripts/results/figures/
```

The trainings in `merge_feature/indel_experiment` (`run_history.py`, `run_fair.py`) skip seeds that are already done,
so a stopped run can simply be started again.

### Names in the code and in the report

| Code | Report |
|---|---|
| `model_d` | D (the original 153 features) |
| `model_d_nosubst` | D - 12 (without the 12 substitution-only SoP features) |
| `model_d_subst2pairs` | E (D - 12 + the 231 pair counts) |
| `model_d_unw2pairs` | E - 4 |
| `model_e_learned` | E-LearnedSoP (the pair counts replaced by one Ridge-learned score) |
| `model_a`, `model_b`, `model_c` | A, B, C |
| `balibase_*` | the same sets on the empirical data |
| `*_noguid` | `*_nostruct` (without the 2 FoldMason structure scores of BAliBASE) |
| `*_cons` | + our consistency scores |
| `*_wa`, `*_wa_<aligner>only` | within-aligner training, one model per aligner |
| `*_hist` | a `run_history.py` run (10 seeds, with train / validation history) |

## The model and credits

The MSA-quality model, its feature extraction and the datasets are **not** the work of this project. They were
developed by **Nimrod Serok and Ksenia Polonsky** (equal contribution), Haim Ashkenazy, Itay Mayrose,
Jeffrey L. Thorne and **Tal Pupko** (Tel Aviv University), and are described in:

> Serok N., Polonsky K., Ashkenazy H., Mayrose I., Thorne J.L., Pupko T. (2026)
> A deep learning–based score to evaluate multiple sequence alignments.
> *Mol. Biol. Evol.* 43:msag173. https://doi.org/10.1093/molbev/msag173

Their code is copied into `model/` from the original repositories,
[`sp_alternative`](https://github.com/nimrodSerokTAU/sp_alternative) (Python, commit 766a6a6) and
[`sp_alternative_cpp`](https://github.com/nimrodSerokTAU/sp_alternative_cpp) (C++, commit 13e3c53), with our changes
applied. [model/CHANGES.md](model/CHANGES.md) lists every change and why, and the git history has the original code,
the bug fixes and our additions as three separate commits. The most important fixes are in `dl_model/modeling/losses.py`
(the RankNet sign, and the direction of the ListNet / approximate-NDCG losses) and `dl_model/batching/batch_generator.py`
(with `per_aligner=True` the aligner labels were not limited to the training families).

This project's own contributions are the analyses, the pair-count and consistency features, the results and the figures.
They are under the MIT license ([LICENSE](LICENSE)); the code in `model/` keeps the terms of its original repositories.
See [REFERENCES.md](REFERENCES.md) for the background papers.
