# Report scripts: one file per result

Every result in the report has one file here, named after the section and the test.
Each file re-runs the analysis that produces the number from the saved runs (minutes). With `--retrain` it also repeats the
trainings behind it (hours, one training at a time). The files only call the real scripts, listed in the last column;
nothing here changes the code or the data. The analysis scripts in `merge_feature/indel_experiment` write their summary
files again into `indel_experiment/results/` (same content); the Ridge/LASSO files and the figures go to `report_scripts/results/`.

## Where the code is

- **Model code: `sp_alternative`** = the code of Serok et al. 2026 (`model/sp_alternative`, github.com/nimrodSerokTAU/sp_alternative)
  with our changes (listed in `model/CHANGES.md`). `setup.sh` makes the link `sp_alternative -> model/sp_alternative`
  that the scripts use. The two changes that matter for the results:
  1. `dl_model/modeling/losses.py`: the RankNet sign (`_ranknet_pairwise`), and the direction of ListNet / approximate NDCG (they gave the most weight to the worst MSAs).
  2. `dl_model/batching/batch_generator.py`: with `per_aligner=True` the aligner labels were not limited to the train/validation families.
- **Experiment code: `merge_feature/indel_experiment/`**
  - tables: `build_model_datasets.py`, `export_full_csvs.py`, `build_b_total.py`, `build_balibase_tables.py`
  - trainings: `run_history.py`, `run_fair.py`, `run_rf.py`, `run_optuna.py`
  - scoring: `paper_metrics.py`; statistics: `compare_10seeds.py`, `family_bootstrap.py`, `equivalence_tests.py`
  - saved runs: `indel_experiment/results/`
- Other code: `analysis/05_consistency/` (consistency features, also linked as `merge_feature/consistency`), `analysis/03_linear_models/` (Ridge/LASSO),
  `analysis/02_feature_selection/` (backward elimination, run inside `sp_alternative/results_analyzer`), `analysis/04_pair_counts/`, `analysis/06_within_aligner/`, `report_scripts/figures/` (figures).
  `analysis/` is ordered like the report sections, see `analysis/README.md`.
- Data: `LAB1/csv/` next to the repository (feature tables; `csv/the data/` = the original tables of Serok et al.), see `data/README.md`.

## Index
Each folder holds the scripts of one report section, in the order of the report. Run a script from any folder,
for example `python report_scripts/4.4_pair_counts/r4_4_1_sim_E_vs_D.py`.

### 4.1 Exploratory data analysis - `4.1_exploratory_data_analysis/`

| Report | File | Result | Underlying script(s) |
| --- | --- | --- | --- |
| 4.1.1 + Figures 1a, 1b | `r4_1_1_feature_correlations.py` | Within families on simulated data, 789 feature pairs have abs(r) of at least 0.95. | cluster_check.py |
| 4.1.2 + Figure 2 | `r4_1_2_feature_clusters.py` | Average-linkage clustering, d = 1 - abs(r), cut at 0.3: 41 groups (simulated) and 38 (empirical). | cluster_check.py |
| 4.1.3 (first bullet) + Section 5 item 5 | `r4_1_3_best_msa_aligner.py` | The best MSA of a family is BAli-Phy's in 99.7% of simulated families (339/340); empirical: Muscle 68%, MAFFT 25%, BAli-Phy 7%. | this file |
| 4.1.3 (second bullet) + Figure 4a | `r4_1_3_aligner_eta2.py` | The aligner explains 54% of the variation in the true d_seq but 81-83% of Model 2's predictions (eta squared). | aligner_analysis.py |
| 4.1.3 (third bullet) + Table 4 (upper rows) + Figure 4b | `r4_1_3_ranking_within_aligner.py` | Within BAli-Phy, Model 2 reached rho = 0.489, SoP 0.403; best single feature, Model 1 and Ridge per aligner. | sop_within_aligner.py, within_aligner_compare.py, within_aligner_features.py |
| 4.1.3 (fourth bullet) + Figure 5 | `r4_1_3_sign_flips.py` | 30 of 150 features change the sign of their Spearman rho with d_seq between aligners. | within_aligner_features.py |

### 4.2 About half of the features are enough - `4.2_backward_elimination/`

| Report | File | Result | Underlying script(s) |
| --- | --- | --- | --- |
| 4.2 + Figure 6 | `r4_2_backward_elimination.py` | Backward elimination keeps full accuracy down to about 20 features; best points 73 (simulated) and 59 (empirical) features. | sequential_elimination_full.py |
| 4.2 (forward selection) | `r4_2_forward_selection.py` | Greedy forward selection with Ridge over 384 features: test rho 0.912 with the first 10, 0.897 with all; Model 2 on the first 10/20/40/60 features: within-family Pearson 0.931 / 0.938 / 0.946 / 0.949. | analysis/03_linear_models/forward_selection/fs_prep.py, fs_run.py, fs_make_csvs.py, replace_subst_linear.py; run_fair.py |


### 4.3 Linear models - `4.3_linear_models/`

| Report | File | Result | Underlying script(s) |
| --- | --- | --- | --- |
| 4.3.1 + Figure 7a | `r4_3_1_ridge_learned_matrix.py` | Ridge: learned 210 weights rho 0.861, BLOSUM62 0.862, identity 0.848, none 0.795; learned vs BLOSUM62 r = 0.33. | analysis/03_linear_models/aa_groups_test.py, ridge_matrix.py, ridge_path.py |
| 4.3.2 + Figure 7b | `r4_3_2_lasso.py` | LASSO: with 72 of the 233 inputs rho is 0.861 (best 0.862). | analysis/03_linear_models/lasso_matrix.py, ridge_matrix.py |

| 4.3.3 (How much / How we checked it) | `r4_3_3_overfitting_gap.py` | Overfitting gap (train minus validation Pearson) 0.003 for D, 0.010 for E, up to 0.015 for C; Optuna, learning curve and random forest do not close it. | analyze_history.py, learning_curve.py, summarize_rf.py |
| 4.3.3 (How we handled it) + Table 3 row E-LearnedSoP | `r4_3_3_e_learnedsop.py` | E-LearnedSoP: success 84.4% vs 82.5%, chosen d_seq -0.0001 [-0.0005, 0.0003], overfitting gap 0.0100 to 0.0044. | analyze_history.py, family_bootstrap.py, paper_metrics.py |

### 4.4 Feature creation I: the pair counts - `4.4_pair_counts/`

| Report | File | Result | Underlying script(s) |
| --- | --- | --- | --- |
| 4.4.1 + Table 3 row 'D - 12 vs. D' | `r4_4_1_sim_D12_vs_D.py` | Without the 12 substitution SoP the chosen MSA is worse in 10/10 seeds (t = 4.98). | compare_10seeds.py, paper_metrics.py |
| 4.4.1 + Table 3 row 'E vs. D' + Figure 8a | `r4_4_1_sim_E_vs_D.py` | With the 231 pair counts (E), E and D are equivalent (TOST). | compare_10seeds.py, equivalence_tests.py, paper_metrics.py |
| 4.4.2 + Table 3 row 'E - 4 vs. E' | `r4_4_2_sim_E4_vs_E.py` | Removing the 4 gap-only SoP from E lowers the ranking (-0.0029, t = -4.78, 0/10). | compare_10seeds.py |
| 4.4.2 + Table 3 row 'A vs. D' | `r4_4_2_sim_A_vs_D.py` | A (all SoP but the 4 gap-only, plus the counts) ranks worse than D (-0.0125). | compare_10seeds.py |
| 4.4.3 + Table 3 Model 1 rows | `r4_4_3_model1_counts_vs_shares.py` | Model 1: raw counts 0.903 vs D 0.917 (t = -3.38), shares 0.912 vs 0.917 (n.s.). | paper_metrics.py |
| 4.4.4 + Table 3 empirical rows + Figure 8b | `r4_4_4_empirical_feature_sets.py` | Empirical: the 12 are not needed, the 210 counts hurt, the 21 gap pairs are enough (B at least as good as D, which beats A); C_gap21 picks as well as D. | family_bootstrap.py, within_aligner_compare.py |
| 4.4.5 check 1 + Table 6 row 1 | `r4_4_5_gap_enrichment_true_alignments.py` | In the 294 BAliBASE references gaps face loop residues (P, N, D, G: 1.24-1.31) more and core residues (I, C, M, L, V: 0.62-0.71) less than expected. | gap_enrichment_reference.py |
| 4.4.5 check 2 + Table 6 row 2 | `r4_4_5_gap_pairs_vs_dseq.py` | Within a family, more gaps facing core residues mean a worse MSA, only on empirical data. | gap_pair_composition.py, gap_pair_composition_wa.py |
| 4.4.5 check 3 + Table 6 row 3 | `r4_4_5_ridge_B_vs_Btotal.py` | Ridge on B beats B_total only on empirical data (rho +0.0021 [0.0012, 0.0032]); the network agrees (per-batch Pearson +0.0104 on empirical data). | ridge_b_vs_btotal.py, paper_metrics.py, family_bootstrap.py, within_aligner_compare.py |

### 4.5 Feature creation II: consistency (with 3.2.3) - `4.5_consistency/`

| Report | File | Result | Underlying script(s) |
| --- | --- | --- | --- |
| 3.2.3 + 4.5 (building the consistency features) | `r4_5_0_consistency_features.py` | cons_respair, cons_respair_gap, cons_column; cons_respair equals the GUIDANCE score on default MAFFT/PRANK MSAs (Pearson 1.0000). | consistency_evaluate.py |
| 4.5.1 + Table 3 rows 'D vs. D + consistency', 'E + consistency' + Figure 9 | `r4_5_1_sim_consistency_gain.py` | Simulated: success rate 82.5% to 86.0%, chosen d_seq 0.0320 to 0.0308, within-BAli-Phy rho 0.50 to 0.62. | eval_baliphy.py, family_bootstrap.py, paper_metrics.py |
| 4.5.2 + Table 3 rows 'D_nostruct vs. D', 'D vs. D + our consistency' | `r4_5_2_empirical_structure_and_consistency.py` | Without the two structure scores the success rate falls by 10 points; our consistency then helps only ranking within MAFFT and BAli-Phy. | family_bootstrap.py, within_aligner_compare.py |

### 4.6 Learning within each aligner - `4.6_within_aligner/`

| Report | File | Result | Underlying script(s) |
| --- | --- | --- | --- |
| 4.6 (steps 1-3) + Table 4 steps 1-3 + Figure 10 | `r4_6_0_steps1to3_within_aligner.py` | Steps 1 and 2 improve rho in all four aligners, step 3 (consistency) in all but Muscle; BAli-Phy rho 0.50 to 0.66. | within_aligner_compare.py |
| 4.6.1 + Table 4 step 4 rows | `r4_6_1_ranking_losses.py` | Kendall: best order (BAli-Phy rho 0.618 to 0.633); approximate NDCG: better pick (regret 0.398 to 0.377); weighted and hybrid weighted RankNet (BAli-Phy-only model): best pick (regret 0.386 to 0.324 and 0.311). | eval_baliphy.py, within_aligner_compare.py |
| 4.6.2 + Table 5 + Figure 11 | `r4_6_2_two_stage_pipeline.py` | Model 2 picks the aligner, then that aligner's model picks the MSA: better than Model 2 alone; with consistency only the full pipeline helps (22% of the gap closed). | two_part_pick_al.py |

### Whole report - in this folder

| Report | File | Result | Underlying script(s) |
| --- | --- | --- | --- |
| Table 7 (each model's own values) | `table7_model_values.py` | Mean of 10 seeds of success rate, chosen d_seq and within-family Pearson for every model. | this file, paper_metrics.py |
| Figures 1-11 | `figures_all.py` | Re-draws the report figures from the saved results into `results/figures/`. | figures/make_figures.py, make_fig01_named.py, make_fig01b.py, make_fig_v3.py |

Name mapping (code to report): model_d = D, model_d_nosubst = D - 12, model_d_subst2pairs = E, model_d_unw2pairs = E - 4, model_e_learned = E-LearnedSoP, model_a/b/c = A/B/C, balibase_* = empirical, *_noguid = *_nostruct (without the 2 structure scores), *_cons = + consistency, *_wa = within-aligner training, *_wa_<aligner>only = one model per aligner, _hist = 10-seed run with train/validation history.
