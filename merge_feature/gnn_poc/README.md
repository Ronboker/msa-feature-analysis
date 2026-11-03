# GNN features for MSA-quality prediction

Adds two graph-neural-network embeddings to every alternative MSA and tests
whether they improve picking the best MSA, compared with the existing Merged
feature set (SoP + base + 231 pair counts).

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
- Code: `classes/msa_gnn.py` (graph + network), `classes/msa_gnn_service.py`.

### Tree-GNN: the guide tree implied by the alignment

- **Graph:** a neighbour-joining tree built from the MSA (Kimura distances
  between its sequences). Nodes are the leaves (sequences) and internal nodes;
  edges are the branches.
- **Node features (4):** number of neighbours, whether it is a leaf, distance
  from the tree's anchor (sum of branch lengths), share of all leaves below it.
- **Edge weight:** 1 / (1 + branch length), so short branches are strong links.
- **What it captures:** the shape and branch lengths of the tree. A different
  alignment of the same sequences gives different distances, so a different tree.
- Code: `classes/tree_gnn.py`, `classes/tree_gnn_service.py`.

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

## What was run

Only a proof of concept on the two OrthoMaM families whose MSA files are in
`sp_alternative/example_data` (23410 and 348262), with Model 1 and 5 seeds.
With two families every test set is a single family, so the result
(`results/poc_summary.csv`: with or without the GNN, the pick never beats the max-SoP pick)
only shows that the pipeline works, not whether the GNN features help.
This part is not in the report.

The extractor code lives in `classes/`. It needs `classes/msa.py` of
`sp_alternative` and `torch_geometric`; the scripts import it from `lab/LAB2`,
a copy of `sp_alternative` with these four files added to its `classes/`.

```
python build_poc.py                                          # poc_base.csv, poc_gnn.csv (+32 gnn_* columns)
python ../indel_experiment/run_fair.py poc_base --config model1
python ../indel_experiment/run_fair.py poc_gnn  --config model1
python poc_summary.py                                        # results/poc_summary.csv
```

For all families, `stream_gnn_from_server.py` reads the MSAs from the lab server
batch by batch (nothing is written on the server) and caches the embeddings per
family; `build_gnn_features.py` then writes `LAB1/csv/merged_features_gnn.csv`
(`merged_gnn` in `run_fair.py`). `check_msa_dir.py` checks that a local MSA
folder has every MSA of the table.

## Files

| File | Role |
|---|---|
| `classes/msa_gnn.py`, `classes/msa_gnn_service.py` | MSA-GNN: graph, network, embeddings for a table |
| `classes/tree_gnn.py`, `classes/tree_gnn_service.py` | Tree-GNN: the same for the NJ tree |
| `build_poc.py`, `poc_summary.py` | the 2-family proof of concept |
| `msa_gnn_features.csv`, `tree_gnn_features.csv`, `results/`, `logs/` | its embeddings, results and training logs |
| `stream_gnn_from_server.py`, `build_gnn_features.py` | embeddings for all families (`stream_report_orthomam.csv`, `gnn_extraction_report.csv`: their run reports) |
| `check_msa_dir.py`, `families.txt` | coverage check of an MSA folder; the 340 OrthoMaM family ids |
