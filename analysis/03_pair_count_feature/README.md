# Part 3 — pair-count feature

**Report / full experiments:** `merge_feature/indel_experiment/` (`python run_batch.py list`),
`merge_feature/consistency/`, and `report_scripts/INDEX.md`.

**This folder keeps:**

| Path | Role |
|---|---|
| `pair_counts/my_new_feature.py` | Compute 231 pair counts for one MSA |
| `pipeline_plugins/` | Plugins copied by `setup.sh` into `sp_alternative_fixed/` (and optional C++) |
| `merge_ksenia_features.py` | Join pair counts onto the OrthoMaM table |
| `indel_experiment/` | Thin fair A–D runners (5 seeds) for smoke tests |

Early pilots live under `merge_feature/` only.
