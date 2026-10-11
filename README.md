# What does a deep-learning MSA quality score rely on?

Code, result tables and figures for the lab project **"Feature importance and pair-count features for deep-learning-based scoring of multiple sequence alignments"** (Ron Boker, Tel Aviv University, 2026).

The project analyses the 153 hand-crafted features used by the deep-learning MSA-quality models of
Serok *et al.* (2026, *Mol. Biol. Evol.*; [doi:10.1093/molbev/msag173](https://doi.org/10.1093/molbev/msag173)), built on the lab pipelines
[`sp_alternative`](https://github.com/nimrodSerokTAU/sp_alternative) (Python: feature extraction, Model 1/Model 2 training and prediction)
and [`sp_alternative_cpp`](https://github.com/nimrodSerokTAU/sp_alternative_cpp) (C++ implementation of the feature extraction and d_seq).
It has four parts:

| Part | Question | Code | Results |
|---|---|---|---|
| 1. Feature importance (pre-trained model) | Which features does the trained model depend on? Ablation (weight zeroing and mean imputation), SHAP, feature bootstrap, z-score/unified scores, correlation clustering (41 clusters) | `analysis/01_feature_importance/` | `results/01_feature_importance/`, `figures/feature_importance/` |
| 2. Feature reduction (retraining) | How many features are needed when the model is retrained? Cluster representatives (RF and DL), sequential backward feature elimination (SBFE), multi-seed validation, LOFO | `analysis/02_feature_reduction/` | `results/02_feature_reduction/` |
| 3. Pair-count features | Can 231 residue-pair counts replace the sum-of-pairs (SoP) features? Model A-D datasets, 5 seeds, paired tests | `analysis/03_pair_count_feature/` | `results/03_pair_count_feature/` |
| 4. Linear models | What do the pair counts encode? Ridge/LASSO learned substitution matrix vs BLOSUM62/PAM250; linear A vs D | `analysis/04_linear_models/` | `results/04_linear_models/` |

## Repository layout

```
msa-feature-analysis/
├── README.md                     # this file
├── REFERENCES.md                 # background papers and software
├── requirements.txt
├── setup.sh                      # fetches the model, applies this project's changes and adds this project's code
├── model/                        # the original model of Serok et al. (git submodules, see below)
│   ├── sp_alternative/           #   Python: features, Model 1 / Model 2 - https://github.com/nimrodSerokTAU/sp_alternative
│   └── sp_alternative_cpp/       #   C++: fast features and d_seq - https://github.com/nimrodSerokTAU/sp_alternative_cpp
├── analysis/
│   ├── 01_feature_importance/    # part 1: ablation, SHAP, bootstrap, unified score, clustering (pre-trained model)
│   ├── 02_feature_reduction/     # part 2: cluster representatives, SBFE, multi-seed validation, LOFO (retraining)
│   ├── 03_pair_count_feature/    # part 3: the 231 pair-count features and the Model A-D experiments
│   │   ├── pair_counts/          #   my_new_feature.py - computes the features for one MSA
│   │   ├── pipeline_plugins/     #   the feature as a plug-in of sp_alternative (python/) and sp_alternative_cpp (cpp/)
│   │   └── indel_experiment/     #   building Model A-D, training (5 seeds), pick-best and paired tests
│   └── 04_linear_models/         # part 4: Ridge/LASSO learned substitution matrix, linear A vs D
├── data/samples/                 # small samples of every data table (1,000 MSAs, 10 families) - see data/README.md
├── results/                      # result tables (csv/json/txt), one folder per part
├── figures/                      # figures produced by the analysis scripts
├── patches/                      # this project's changes to the two lab pipelines
└── exploratory/gnn/              # GNN proof of concept (exploratory, not part of the main results)
```

Scripts in `analysis/01_*` and `analysis/02_*` locate their data relative to `sp_alternative/results_analyzer`;
`setup.sh` copies them there, so run them from `model/sp_alternative/results_analyzer/`.

## Setup

```bash
git clone --recurse-submodules https://github.com/Ronboker/msa-feature-analysis.git
cd msa-feature-analysis
conda create -n msa-features python=3.10 && conda activate msa-features
pip install -r requirements.txt
./setup.sh                                   # fetches the model (submodules), applies the patches, copies the scripts
export PYTHONPATH="$(pwd)/model/sp_alternative:$PYTHONPATH"
```

## Data

Small samples of every table (1,000 MSAs from 10 families) are in `data/samples/` and are enough to run the scripts.
The full tables (about 6 GB) are not in the repository; see [data/README.md](data/README.md) for what they contain and how they are built.

| File | Rows | Used by |
|---|---|---|
| `orthomam_features_w_aligner_090426.csv` | 545,700 | parts 1-2, input to part 3 |
| `balibase_features_w_aligner_090426.csv` | 471,573 | part 2 |
| `merged_features_ordered.csv` (OrthoMaM + 231 pair counts) | 544,637 | parts 3-4 |
| `Model_A.csv` ... `Model_D.csv`, `orthomam_first_model.csv` | 544,637 each | parts 3-4 |

Pair counts for a single MSA can be computed with
`python analysis/03_pair_count_feature/pair_counts/my_new_feature.py <msa.fasta> [out.csv]`
(sanity check printed: pairs counted = n(n-1)/2 x columns). `analysis/03_pair_count_feature/merge_ksenia_features.py`
joins the per-MSA pair counts onto the OrthoMaM table on (`code1`, `code`);
`analysis/03_pair_count_feature/indel_experiment/build_model_datasets.py` and `export_full_csvs.py` build the Model A-D tables.

## Reproducing the results

All scripts are run from their own folder. Random seeds are fixed in the scripts (5 seeds: 12345, 1, 2, 3, 4 for part 3;
42 and 1234 for part 2; 42 for the linear models).

| Result | Command (folder) | Output |
|---|---|---|
| Ablation of the pre-trained model (weight zeroing) | `python ablation_pretrained.py` (`model/sp_alternative/results_analyzer`, after `setup.sh`) | `ablation_output/ablation_summary.csv` |
| Mean-imputation ablation | `python imputation_ablation.py` | `imputation_ablation_results.csv` |
| SHAP vs ablation, z-score combination | `python compare_shap_ablation.py`, `python contradiction_analysis.py`, `python impact_pct_chart.py` | figures |
| Feature bootstrap (200 x 50% of features) | `python feature_bootstrap.py` / `bootstrap_analysis.py` | `bootstrap_results.csv` |
| Unified score (ablation + SHAP + bootstrap) | `python unified_score.py` | `unified_scores.csv` |
| Correlation clustering (average linkage, distance 1-\|r\|, cut at \|r\| = 0.8, 41 clusters) and representative selection | `python cluster_rep_by_consensus.py`, `python cluster_viz.py` | `cluster_assignments_full.csv` |
| 153 vs cluster representatives (RF and DL) | `python architecture_comparison.py`, `python final_comparison.py` | figures |
| SBFE with retraining | `python sequential_elimination_full.py --dataset orthomam --model model2` (also `balibase`, `model1`) | `sbfe_full/.../sbfe_full_history.csv` |
| Multi-seed validation of SBFE feature sets | `python validate_feature_sets.py --dataset orthomam --model model2` | `validation_results.csv` |
| Model A-D, 5 seeds, Model 1 and Model 2 | `bash run_all_fair.sh`, `bash run_all_model1.sh` (`analysis/03_pair_count_feature/indel_experiment`) | `results/*_fair.json` |
| Pick-best vs max-SoP | `python pick_best_vs_sop.py` | `pick_best/pick_best_summary.json` |
| Paired per-family tests (Wilcoxon, Holm) | `python paired_tests.py` | `results/paired_tests.csv` |
| Learned substitution matrix (Ridge) | `python ridge_matrix.py` (`analysis/04_linear_models`) | `results.txt`, `learned_matrix.csv`, `heatmaps.png` |
| LASSO path | `python lasso_matrix.py` | `lasso_results.txt`, `lasso_path.png` |
| Linear A vs D vs E | `python compare_AD.py`, `python compare_AD_weights.py` | `compare_AD*_results.txt` |

Training the deep models needs a GPU or several hours of CPU per run; the linear models (part 4) run in under a minute
on a laptop with ~4 GB RAM. Scripts that train several Keras models in one process call
`tf.keras.backend.clear_session()` between runs to avoid a memory leak.

## The model and credits

The MSA-quality model, its feature extraction and the datasets are **not** the work of this project. They were
developed by **Nimrod Serok and Ksenia Polonsky** (equal contribution), Haim Ashkenazy, Itay Mayrose,
Jeffrey L. Thorne and **Tal Pupko** (Tel Aviv University), and are described in:

> Serok N., Polonsky K., Ashkenazy H., Mayrose I., Thorne J.L., Pupko T. (2026)
> A deep learning–based score to evaluate multiple sequence alignments.
> *Mol. Biol. Evol.* 43:msag173. https://doi.org/10.1093/molbev/msag173

Their code is included in `model/` as git submodules that point to the original repositories,
[`sp_alternative`](https://github.com/nimrodSerokTAU/sp_alternative) (Python) and
[`sp_alternative_cpp`](https://github.com/nimrodSerokTAU/sp_alternative_cpp) (C++), pinned to the exact commits used here
(766a6a6 and 13e3c53). The code is referenced, not copied: copyright remains with its authors, and its terms of use are
those of the original repositories. Changes made during this project are kept separately in `patches/` and applied by `setup.sh`.

This project's own contributions are the analyses in `analysis/`, the pair-count feature, the results and the figures.

## Background

See [REFERENCES.md](REFERENCES.md) for the background papers.

## Citation

If you use this code, please cite the original method:
Serok N., Polonsky K., Ashkenazy H., Mayrose I., Thorne J.L., Pupko T. (2026) A deep learning–based score to evaluate multiple sequence alignments. *Mol. Biol. Evol.* 43:msag173. https://doi.org/10.1093/molbev/msag173

## License

Add a license before making the repository public (for example MIT), and check with the lab that
`sp_alternative` may be referenced in this way.
