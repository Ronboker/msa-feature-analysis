# §4.4 + §3.2.2 — Pair counts (Ron)

| Path | Role |
|---|---|
| `my_new_feature.py` | Compute 231 residue-pair counts for one MSA |
| `merge_ksenia_features.py` | Join pair counts onto the OrthoMaM table |
| `pipeline_plugins/` | Python/C++ plugins copied by `setup.sh` into `sp_alternative_fixed/` |
| `indel_experiment/` | Thin fair A–D runners (5 seeds) for smoke tests |
| `pair_counts/my_new_feature.py` | Symlink to `../my_new_feature.py` (old path) |

Full trainings: `merge_feature/indel_experiment/` (`python run_batch.py list`).  
Report replay: `report_scripts/r4_4_*.py`.
