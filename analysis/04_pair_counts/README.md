# §4.4 + §3.2.2 — Pair counts (Ron)

| Path | Role |
|---|---|
| `pair_counts/my_new_feature.py` | Compute 231 pair counts for one MSA |
| `pipeline_plugins/` | The Python and C++ pair-count plugins (already inside `model/`, see `model/CHANGES.md`) |
| `merge_ksenia_features.py` | Join pair counts onto the OrthoMaM table |
| `indel_experiment/` | Thin fair A–D runners (5 seeds) for smoke tests |

Full trainings: `merge_feature/indel_experiment/` (`python run_batch.py list`).  
Report replay: `report_scripts/4.4_pair_counts/`.
