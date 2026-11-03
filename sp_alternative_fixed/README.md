# sp_alternative (fixed copy)

This is the code of Serok et al. (2026), from
https://github.com/nimrodSerokTAU/sp_alternative (base commit 766a6a6),
with the local changes we made for this project. Only code and config files
are copied here. The example data and the full history are in the original repository.

Fixes we made (see also ../patches/sp_alternative_local_changes_31oct.patch):
- dl_model/modeling/losses.py: RankNet sign, and the direction of ListNet and NDCG
  (so that a lower d_seq means a better rank).
- dl_model/batching/batch_generator.py: aligner mask for within-aligner training.
- results_analyzer/: our analysis scripts (feature correlation, clustering,
  ablation and elimination).

The scripts in ../merge_feature and ../report_scripts run this code through
LAB1/sp_alternative (a link in the working copy, not in git).
