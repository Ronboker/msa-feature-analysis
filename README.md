# What does a deep-learning MSA quality score rely on?

Lab project by **Ron Boker** (Tel Aviv University, 2026).  
Supervisors: Tal Pupko · Ksenia Polonsky · with Nimrod Serok.

We study the 153 features of **MSA-DL** (Serok *et al.* 2026, *Mol. Biol. Evol.* [doi:10.1093/molbev/msag173](https://doi.org/10.1093/molbev/msag173)): which features matter, whether 231 pair counts can replace SoP, and whether consistency / within-aligner ideas help.

## Quick start

```bash
git clone https://github.com/Ronboker/msa-feature-analysis.git
cd msa-feature-analysis
conda create -n msa-features python=3.10 && conda activate msa-features
pip install -r requirements.txt
./setup.sh
export PYTHONPATH="$(pwd)/model/sp_alternative:$PYTHONPATH"
```

Replay a report number (see [`report_scripts/INDEX.md`](report_scripts/INDEX.md)):

```bash
python report_scripts/4.4_pair_counts/r4_4_1_sim_E_vs_D.py           # from saved runs
python report_scripts/4.4_pair_counts/r4_4_1_sim_E_vs_D.py --retrain # also retrain
```

## Where is what

| What | Where |
|---|---|
| Report numbers / figures | `report_scripts/` (`INDEX.md`) |
| Code in report §4 order | `analysis/` (`01`…`06` — see `analysis/README.md`) |
| 231 pair counts (Ron) | `analysis/04_pair_counts/my_new_feature.py` · also `model/my_new_feature.py` |
| Consistency features (Ron) | `analysis/05_consistency/` |
| Ridge / LASSO (§4.3) | `analysis/03_linear_models/` |
| Within-aligner (§4.6) | `analysis/06_within_aligner/` |
| Main trainings | `merge_feature/indel_experiment/` |
| Model code + our fixes | `model/` (`model/CHANGES.md`) |

## Layout

```
msa-feature-analysis/
├── setup.sh
├── model/                 # Serok et al. + our fixes (see model/CHANGES.md)
├── analysis/              # §4.1 → §4.6
├── merge_feature/         # heavy trainings (indel_experiment, …)
├── report_scripts/        # one script per report result
├── data/samples/          # small CSV samples
└── results/ , figures/
```

Full feature tables (~6 GB) are not in git — put them in `LAB1/csv/` next to this repo (see `data/README.md`).

## Model and license

MSA-DL and its datasets are from Serok, Polonsky, Ashkenazy, Mayrose, Thorne and Pupko — code lives in `model/` (from [`sp_alternative`](https://github.com/nimrodSerokTAU/sp_alternative) / [`sp_alternative_cpp`](https://github.com/nimrodSerokTAU/sp_alternative_cpp); every change is listed in [`model/CHANGES.md`](model/CHANGES.md)).

This project's analyses, pair-count and consistency features, results and figures are [MIT](LICENSE). Code under `model/` keeps its original terms.

> Serok N., Polonsky K., Ashkenazy H., Mayrose I., Thorne J.L., Pupko T. (2026)  
> A deep learning–based score to evaluate multiple sequence alignments.  
> *Mol. Biol. Evol.* 43:msag173. https://doi.org/10.1093/molbev/msag173

More papers: [`REFERENCES.md`](REFERENCES.md).
