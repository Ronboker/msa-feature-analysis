# GNN features for MSA-quality prediction

Adds two graph-neural-network embeddings to every alternative MSA and tests
whether they improve picking the best MSA, compared with the existing Merged
feature set (SoP + base + 231 pair counts).

All computation runs on this computer. The university server is only the source
of the MSA files: they are copied once, read-only.

## The two GNN models

Both are small graph convolutional networks (2 GCN layers, 32 hidden units, mean
pooling, a linear layer to 16 numbers). They differ in which graph they read.

### MSA-GNN: the alignment as a chain of columns

- **Graph:** one node per alignment column. Each column is linked to the columns
  right before and after it, so the graph is a chain as long as the MSA.
- **Node features (23):** the frequencies of the 20 amino acids and the gap in
  that column, the column's Shannon entropy, and its gap ratio.
- **What it captures:** the column profile of the alignment. After two GCN
  layers each column also mixes in its two neighbours on each side, so the
  embedding reflects local patterns (conserved blocks, gap-rich stretches), not
  just column averages.
- Code: `../classes/msa_gnn.py` (graph + network), `../classes/msa_gnn_service.py`.

### Tree-GNN: the guide tree implied by the alignment

- **Graph:** a neighbour-joining tree built from the MSA (Kimura distances
  between its sequences). Nodes are the leaves (sequences) and internal nodes;
  edges are the branches.
- **Node features (4):** number of neighbours, whether it is a leaf, distance
  from the tree's anchor (sum of branch lengths), share of all leaves below it.
- **Edge weight:** 1 / (1 + branch length), so short branches are strong links.
- **What it captures:** the shape and branch lengths of the tree. A different
  alignment of the same sequences gives different distances, so a different tree.
- Code: `../classes/tree_gnn.py`, `../classes/tree_gnn_service.py`.

### Limitation: the networks are not trained

Both extractors keep their initial random weights, fixed by a seed, so every run
gives the same embeddings. They act as a fixed, non-linear random projection of
the MSA and of its tree. The 16 numbers carry real information about the input,
but nothing tuned them to predict MSA quality. If this benchmark shows a signal,
the natural next step is to train the GNNs, end to end or with a
self-supervised objective.

### How they plug into the quality model

The 32 `gnn_*` columns are appended to the Merged table (390 columns -> 422)
and treated like any other feature by both DL configurations:

- **Model 1** (regression): mse loss, standard batches and scalers.
- **Model 2** (ranking): custom_mse loss, batches of MSAs from the same family,
  rank scalers. This is the one that picks the best MSA per family.

## The process

Run everything from this folder (`lab/LAB2/run_GNN`) in the `dl_model_env`
environment. Steps 1 and 2 touch the server; steps 3-4 are local.

### 1. Find the MSA folder on the server (skip if you have the path)

```
./locate_msa_dir.sh user@server.university.ac.il [search_root]
```

Read-only `find` over ssh. The folder you want is the parent of the family
folders (`.../alternative_msas/23410/*.fasta` -> `.../alternative_msas`).

### 2. Copy the MSAs to this computer (~17 GB, resumable)

```
./fetch_msas.sh user@server.university.ac.il:/path/to/alternative_msas
```

or, if the server share is mounted, `./fetch_msas.sh /Volumes/.../alternative_msas`.
Copies only the 340 families in `families.txt` into `lab/the data/alternative_msas`,
then checks every MSA in merged_features has its file. If the copy stops, run
the same command again.

### 3. Run the benchmark (~1.5 h features + ~2 h training)

```
./run_gnn_benchmark.sh "../../the data/alternative_msas" 4
```

1. `check_msa_dir.py`: stops if any family is incomplete.
2. `build_gnn_features.py`: 32 GNN columns for all 544,637 MSAs, 4 parallel
   workers, cached per family in `gnn_cache/` (an interrupted run resumes).
   Writes `lab/csv/merged_features_gnn.csv`.
3. `run_fair.py`: Merged and Merged + GNN, Model 2 and Model 1, 5 seeds each,
   split by family id so both sides test the same 68 families in every seed.
   Merged is re-run here so both sides use LAB2's dl_model.
4. `analyze_fair.py`, `paired_tests.py`: tables, charts and paired tests.

### 4. Read the results

In `results/`:

- `fair_summary.csv`, `fair_bars_model1.png`, `fair_bars_model2.png`: mean ± std over seeds.
- `paired_tests.csv`, `paired_tests.png`: the "Merged + GNN vs Merged" row answers
  the question, family by family, for within-family Spearman, regret and top50.

## Files

| File | Role |
|---|---|
| `families.txt` | the 340 OrthoMaM family ids (code1) to copy |
| `locate_msa_dir.sh` | step 1 |
| `fetch_msas.sh` | step 2 |
| `check_msa_dir.py` | coverage check of an MSA folder |
| `build_gnn_features.py` | GNN feature extraction for all families |
| `run_gnn_benchmark.sh` | step 3, the whole local run |
| `run_fair.py` | training over 5 seeds with family-id split |
| `pick_best_vs_sop.py`, `analyze_fair.py`, `paired_tests.py` | evaluation |
| `build_poc.py`, `poc_summary.py`, `poc_*.csv`, `models/`, `results/` | the 2-family proof of concept |
