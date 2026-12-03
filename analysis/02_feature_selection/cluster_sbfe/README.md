# Backward elimination on the TAU cluster, 5 split seeds (Tal's request, Dec 2026)

## Description

The backward elimination of Fig. 8 (`../sequential_elimination_full.py`) ran once, on one train/test split, and chose
features and the best round on the test families. `sbfe_multi.py` repeats it with three changes, so it can be averaged:

1. three-way split by family (MSA-batch): train 64% / validation 16% / test 20%; the permutation importance and the
   best round use the validation families only, the test value is only recorded;
2. any split seed (`--seed`), and the network weights are seeded with it;
3. one aligner at a time (`--aligner`): the model is trained and tested on that aligner's alternative MSAs only
   (= "one model per aligner", the `_ALonly` runs of `run_history.py`).

Each round retrains Model 2 on the remaining features, computes the permutation importance of every feature on the
validation families, and removes the least important one (one feature per round, as in Fig. 8). A run on all aligners
stops when the validation Spearman falls below 0.85 (as in Fig. 8); a run on one aligner stops when it falls below 90%
of its own full-feature value (within-aligner values already start below 0.85: BAli-Phy about 0.5-0.66).
For E + consistency the 210 amino-acid pair counts are one unit and the 21 gap pair counts another (146 units, not 375).

The 22 runs, each with 5 split seeds (1234, 42, 7, 99, 2024; the seeds of `../validate_feature_sets.py`) = 110 jobs:

| Data | Feature set | Aligners | Runs | Lines of `tasks.txt` |
|---|---|---|---|---|
| simulated (orthomam), empirical (balibase) | D (153 / 155 features) | all | 2 | 11-15, 26-30 |
| simulated, empirical | D + consistency (156 / 158) | all | 2 | 6-10, 21-25 |
| simulated, empirical | E + consistency (375 / 377) | all | 2 | 1-5, 16-20 |
| simulated, empirical | D + consistency | MAFFT, PRANK, Muscle5, BAli-Phy, each alone | 8 | 31-110 |
| simulated, empirical | E + consistency | MAFFT, PRANK, Muscle5, BAli-Phy, each alone | 8 | 31-110 |

The jobs run in the shared pool at the lowest priority (`--nice`), outside working hours (nights and weekends), with
4 CPUs and 12 GB each, so other people's jobs always start first. Every run is resumable: a job that is stopped (time
limit, preemption) continues next time from its last finished round (`history.csv`).

## Files

| File | Role |
|---|---|
| `sbfe_multi.py` | one elimination run (dataset, feature set, aligner, seed) |
| `tasks.txt` | the 110 runs, one per line: `<dataset> <variant> <aligner> <seed>` (longest first) |
| `run_sbfe.sbatch` | Slurm job: runs line `$SLURM_ARRAY_TASK_ID` of `tasks.txt`, 3 rounds per python process, until the run ends |
| `submit_night.py` | submits the unfinished runs for one time window (a night, or a weekend), optionally after a one-round check |
| `pull_results.py` | Mac: copies `results/` and `logs/` from the cluster (once, or every N minutes) and runs `aggregate_sbfe.py` |
| `aggregate_sbfe.py` | mean and SD over the 5 seeds, smallest set within 0.005 of the full set, how many seeds keep each feature |

## Running

All Mac commands below assume an open SSH master connection (the cluster asks for a password; with the master it is
asked once). Open it once per session, Mac terminal, VPN on:
```bash
ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il
S="ssh -o ControlPath=$HOME/.ssh/cm_%r@%h_%p"
```
Server commands are typed after `ssh -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il`
(the prompt is then `[ronboker1@powerslurm-login... ]$`, not `ronboker@Rons-MacBook-Pro`).

### 1. Upload code and tables (Mac)
```bash
cd "/Users/ronboker/Desktop/Computer science/cs-programs/lab/LAB1"
rsync -av -e "$S" --exclude sp_alternative --exclude results --exclude logs --exclude aggregate \
      msa-feature-analysis/analysis/02_feature_selection/cluster_sbfe/ ronboker1@slurmlogin.tau.ac.il:~/sbfe/
rsync -av -e "$S" --exclude __pycache__ msa-feature-analysis/model/sp_alternative/dl_model ronboker1@slurmlogin.tau.ac.il:~/sbfe/sp_alternative/
$S ronboker1@slurmlogin.tau.ac.il "mkdir -p ~/sbfe/data ~/sbfe/logs"
rsync -av -e "$S" "csv/the data/orthomam_features_w_aligner_090426.csv" "csv/the data/balibase_features_w_aligner_090426.csv" \
      ronboker1@slurmlogin.tau.ac.il:~/sbfe/data/                                    # D, 1 GB
rsync -av -e "$S" csv/consistency/Model_D_cons.csv csv/consistency/Model_E_cons.csv \
      csv/balibase/BAliBASE_Model_D_cons.csv csv/balibase/BAliBASE_Model_E_cons.csv \
      ronboker1@slurmlogin.tau.ac.il:~/sbfe/data/                                    # D_cons and E_cons, 3 GB
```
On the server, `conda activate msa` (after `module load miniconda3-24.5.0`) must have TensorFlow, pandas, scipy and
scikit-learn; `run_sbfe.sbatch` uses partition `power-general-shared-pool`, account `public-users_v2`.

### 2. Check (server): one round of each new table, before a long submission
```bash
cd ~/sbfe
EXTRA_ARGS="--max-rounds 1" sbatch --array=11,26 --time=01:30:00 run_sbfe.sbatch    # D (orthomam, balibase)
EXTRA_ARGS="--max-rounds 1" sbatch --array=1,6,16,21,61 --time=01:30:00 run_sbfe.sbatch  # D_cons, E_cons, one aligner
# when they end:
grep "features\|round 0\|Traceback" logs/sbfe_<job>_*.out
sacct -j <job> --format=JobID%20,State,Elapsed,MaxRSS | grep batch
```
Expected: `... families, 153 features` (orthomam D; balibase 155), `round 0: ... val 0.9x test 0.9x ... (N min)`,
`stopped after --max-rounds`, and MaxRSS below 12 GB.

### 3. Submit (server)
```bash
python submit_night.py --start 20:00 --end 8                     # every unfinished run, 20:00-08:00
python submit_night.py --start 20:00 --end 8 --only "D all"      # Model D only
python submit_night.py --start 20:00 --end 2026-12-06T08:00      # a longer window, e.g. a weekend
python submit_night.py --start now --check --check-tasks 1,6,16,21,61   # one round of these tasks first;
                                                                 # the runs start only if the check ends without an error
python submit_night.py --dry-run ...                             # print the sbatch commands only
```
A job that starts late only gets the time left (`--deadline` + `--time-min`); runs that cannot start in time are
removed and submitted again next time. Stop everything with `scancel <job>`; the runs continue from their last round.

### 4. Follow the runs (server)
```bash
squeue -u ronboker1
for f in results/*/history.csv; do echo "$f: $(($(wc -l < $f) - 1)) rounds"; tail -n 1 $f; done
ls results/*/summary.json | wc -l                                       # finished runs (of 110)
sacct -j <job> --format=JobID%20,State,Elapsed,MaxRSS | grep batch      # OUT_OF_MEMORY / TIMEOUT
```

### 5. Results back to the Mac, and the average over seeds
```bash
cd ".../msa-feature-analysis/analysis/02_feature_selection/cluster_sbfe"
python pull_results.py              # copies results/ and logs/, then aggregate_sbfe.py; --every 60: every 60 min
```
`aggregate/summary.csv`: per run the full-feature value, the smallest number of features within 0.005 of it (mean
over seeds), and how many features all 5 seeds keep; `aggregate/curves.png`: the elimination curves.

## Time and resources (measured, 3 Dec 2026)

* A round of `orthomam D` takes 6-11 min with all 153 features (4 CPUs), `balibase D` about twice that; rounds get
  shorter as features are removed. A D run is about 140 rounds: about 10 h (orthomam) and 15-20 h (balibase).
  The per-aligner runs use a quarter of the MSAs and are correspondingly faster.
* Memory: about 5.5 GB. TensorFlow keeps memory from round to round (about 1 GB per round; the first night ran out of
  16 GB after ~10 rounds), so `run_sbfe.sbatch` starts a new python process every `CHUNK` rounds (default 3), which
  continues from `history.csv` with clean memory.
* The network uses about 1.5 of the CPUs; 4 per job is enough.

## Arguments of `sbfe_multi.py`

1. `--dataset`: `orthomam` (simulated) or `balibase` (empirical); also chooses the hyper-parameters of Fig. 8.
2. `--variant`: feature set, `D`, `D_cons` or `E_cons` (the tables are listed in `TABLES` at the top of the script).
3. `--aligner`: `all`, or `mafft`, `prank`, `muscle`, `baliphy` to train and test on one aligner's MSAs only.
4. `--seed`: split seed (families into train/validation/test) and network seed.
5. `--data-dir`: folder with the tables (default `data`); `--data` gives one table path instead.
6. `--out`: results folder; each run writes `<out>/<dataset>_<variant>_<aligner>_seed<seed>/` with `history.csv`
   (one row per round: number of units and features, validation and test Spearman, removed feature(s), minutes),
   `all_features.txt`, and at the end `best_by_validation_features.txt` and `summary.json`.
   `--name`: name in the output folder instead of the variant.
7. `--drop`: features removed per round (default 1, as in Fig. 8).
   `--drop-frac`: instead, remove this fraction of the remaining features per round (at least 1), e.g. 0.05.
8. `--perm-repeats`: permutations per feature for the importance (default 1, as in Fig. 8).
9. `--group-pairs`: the 210 amino-acid pair counts are removed and permuted as one unit (`pairs_aa210`) and the 21 gap
   pair counts as another (`pairs_gap21`); `run_sbfe.sbatch` uses it for E + consistency.
10. `--floor`: stop when the validation Spearman falls below this value (default 0.85, as in Fig. 8); used for the
    runs on all aligners.
11. `--floor-frac`: stop when the validation Spearman falls below this fraction of the run's own full-feature value;
    `run_sbfe.sbatch` uses 0.9 (a drop of 10%) for the per-aligner runs. `--floor-drop`: the same with an absolute drop.
12. `--min-features`: never go below this number of units (default 1).
13. `--max-rounds`: stop after this many rounds in this process (the run continues on the next call).

Environment variables of `run_sbfe.sbatch`: `CHUNK` (rounds per python process, default 3), `FLOOR_FRAC` (default 0.9),
`EXTRA_ARGS` (passed to `sbfe_multi.py` for a single call, e.g. `"--max-rounds 1"` for the check).
