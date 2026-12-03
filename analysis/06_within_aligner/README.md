# §4.6 — Learning within each aligner

Scripts for report §4.6 (within-aligner ranking, SoP-within-aligner, two-stage pipeline).

| File | Role |
|---|---|
| `within_aligner_features.py` | Feature↔d_seq Spearman inside each aligner |
| `within_aligner_compare.py` | Compare normal Model 2 vs within-aligner runs |
| `sop_within_aligner.py` | Default SoP ranking inside each aligner |
| `aligner_analysis.py` | Aligner η² / within-aligner baselines |
| `two_part_pick.py` / `two_part_pick_al.py` | Two-stage pipeline (pick aligner, then MSA) |
| `gap_pair_composition_wa.py` | Gap-pair composition within family × aligner |
| `python ../../merge_feature/indel_experiment/run_batch.py within_aligner` | Runs the `within_aligner` recipe (run from `merge_feature/indel_experiment`) |

Training still uses `merge_feature/indel_experiment/run_history.py --within-aligner`.  
The report scripts run them from `merge_feature/indel_experiment/` (outputs go to its `results/`): `cd merge_feature/indel_experiment && python ../../analysis/06_within_aligner/<script>.py`.

Report replay: `report_scripts/4.6_within_aligner/`.
