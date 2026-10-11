# GNN proof of concept (exploratory)

Exploratory; not part of the main results (GNNs are a possible next step). Copied from the `LAB2` working copy.

Two small graph convolutional networks embed each alternative MSA: an MSA-GNN over the chain of alignment
columns and a Tree-GNN over a neighbour-joining tree built from the MSA. The embeddings are added to the
feature table and compared with the same model without them (Model 1, 5 seeds). See `run_GNN/README_GNN.md`.

- `classes/` - the graph builders and networks (copy into `sp_alternative/classes/`)
- `run_GNN/` - feature extraction, the benchmark and its analysis
- `sp_alternative_cpp/run_gnn_benchmark_pipeline.py` - end-to-end benchmark script
- `results/` - results of the proof of concept (few families; not conclusive)

Extra requirements: `torch`, `torch_geometric`.
Paths in these scripts assume the original `LAB2` working-copy layout (sp_alternative with these files added, data in `../csv`).
