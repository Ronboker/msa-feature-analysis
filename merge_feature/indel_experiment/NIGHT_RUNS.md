# Archived batch shells

Dated night runs and long one-off orchestration scripts were moved here from
`merge_feature/indel_experiment/` so the main folder shows the real entry points:

- **Training / analysis API:** `run_history.py`, `run_fair.py`, `run_rf.py`, `run_optuna.py`, …
- **Common batches:** `python run_batch.py <recipe>` (see `python run_batch.py list`)
- **Thin `.sh` wrappers** in the parent folder still call those recipes (same names as before)

Scripts in this folder are **unchanged in what they run** (same flags, seeds, tags).
They `cd` to the parent `indel_experiment/` directory so paths to `run_history.py` still work.

## Night runs (Oct 2026)

| Script | Role |
|---|---|
| `run_night_25oct.sh` | D vs E checks 1–3 |
| `run_night_26oct.sh` | Check 4 |
| `run_night_27oct.sh` | BAliBASE replication |
| `run_night_28oct.sh` | OrthoMaM D_cons ranking losses |
| `run_night_29oct.sh` | Follow-up night |
| `run_night_31oct.sh` | Full combination: consistency + per-aligner + hybrid RankNet + two-stage |
| `run_night_31oct_b.sh` | BAliBASE without SoP / GUIDANCE controls |
| `run_night_31oct_c.sh` | Extend report comparisons to 10 seeds |
| `run_night_b_total.sh` | B vs B_total (gap residue type) |
| `run_night_cons_nostruct.sh` | D + consistency without structure scores |
| `run_all_now.sh` | Chains night 25→26→27 |

Re-run example:

```bash
cd merge_feature/indel_experiment
nohup bash archive_night_runs/run_night_31oct.sh > logs/run_night_31oct.log 2>&1 &
```

## Other archived one-offs

| Script | Role |
|---|---|
| `run_balibase.sh` / `run_balibase_ladder.sh` | Empirical feature-set ladder |
| `run_baliphy_next.sh` | Within-BAli-Phy ranking improvements |
| `run_confirm_learned.sh` / `run_learned231.sh` | E-LearnedSoP variants |
| `run_model_e_variants.sh` | Overfitting-reduction variants of E |
| `run_optuna.sh` / `run_optuna_resume.sh` | Hyperparameter search |
| `run_within_aligner_2.sh` | Steps A2–A3 (one model per aligner) |
| `run_after_night.sh` | Post-processing: paper_metrics + family bootstrap |

## Kept in parent (via `run_batch.py`)

`fair`, `model1`, `model_d`, `d_10seeds`, `a_10seeds`, `replace_sop`,
`replace_sop_10seeds`, `replace_all_10seeds`, `history`, `history_all`, `rf`,
`learning_curve`, `fs_checkpoints`, `aa_groups_a`, `aa_groups_d`, `clustered_a`,
`within_aligner`.

`server_survey.sh` stays in the parent (read-only server helper, not a training batch).
