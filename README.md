# What does a deep-learning MSA quality score rely on?

Lab project by **Ron Boker** (Tel Aviv University, 2026).  
Supervisor: Tal Pupko · with Ksenia Polonsky · advisor: Nimrod Serok.

We study the 153 features used by **MSA-DL** (Serok *et al.* 2026, *Mol. Biol. Evol.* [doi:10.1093/molbev/msag173](https://doi.org/10.1093/molbev/msag173)): which features matter, whether 231 pair counts can replace SoP, and whether new consistency / within-aligner ideas help.

## Quick start

```bash
git clone https://github.com/Ronboker/msa-feature-analysis.git
cd msa-feature-analysis
conda create -n msa-features python=3.10 && conda activate msa-features
pip install -r requirements.txt
./setup.sh
export PYTHONPATH="$(pwd)/sp_alternative_fixed:$PYTHONPATH"
```

`./setup.sh` points the experiments at **`sp_alternative_fixed/`** (Nimrod’s model code with our few bug fixes already inside). You do **not** need to apply a patch yourself.

Small data samples: `data/samples/`.  
Full tables (~6 GB) are not in git — see `data/README.md`.

## Where is what

| What you want | Go here |
|---|---|
| Numbers from the written report | `report_scripts/` (start with `INDEX.md`) |
| Main experiments | `merge_feature/indel_experiment/` — `python run_batch.py list` |
| Ridge / LASSO | `ridge_matrix/` |
| Feature importance / SBFE | `analysis/01_*`, `analysis/02_*` (often from `sp_alternative_fixed/results_analyzer/` after setup) |
| Pair counts for one MSA | `analysis/03_pair_count_feature/pair_counts/my_new_feature.py` |

Report names: **D** = all 153 features; **E** = D without the 12 substitution-only SoP, plus 231 pair counts. See `report_scripts/INDEX.md`.

## Folder layout (short)

```
msa-feature-analysis/
├── setup.sh
├── sp_alternative_fixed/    # Nimrod’s code + our fixes (this is what you run)
├── analysis/                # our parts 1–2 + pair-count plugin
├── merge_feature/           # main report experiments
├── ridge_matrix/
├── report_scripts/
├── data/samples/
├── results/ , figures/
├── patches/                 # optional: record of what we changed vs Nimrod’s GitHub
└── exploratory/gnn/
```

## The model code (Nimrod) + our fixes

Almost all MSA-DL training/feature code is from **Nimrod Serok** (and co-authors):

- https://github.com/nimrodSerokTAU/sp_alternative  
- https://github.com/nimrodSerokTAU/sp_alternative_cpp  

We keep that code here as **`sp_alternative_fixed/`**, with a few bug fixes already applied:

1. **RankNet loss** — pairwise sign was reversed  
2. **ListNet / approx-NDCG** — weighted the worst MSAs instead of the best  
3. **Within-aligner training** — aligner labels were not filtered to train/validation families  

`patches/` only documents those changes against Nimrod’s public repo. You don’t need it to run anything.

**Our own work:** analyses, 231 pair counts, consistency features, experiment scripts, results/figures.

## Data

- In git: `data/samples/`  
- Not in git: full ~6 GB tables (too big) — put under `csv/` locally; contact the author  

## License

- **Our code** (analysis, experiments): [MIT](LICENSE)  
- **Nimrod’s model code**: still his; we ship it with the fixes above  

## Citation

Serok N., Polonsky K., Ashkenazy H., Mayrose I., Thorne J.L., Pupko T. (2026) A deep learning–based score to evaluate multiple sequence alignments. *Mol. Biol. Evol.* 43:msag173. https://doi.org/10.1093/molbev/msag173

More papers: `REFERENCES.md`.
