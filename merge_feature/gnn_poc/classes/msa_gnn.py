
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY-"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ALPHABET)}


def msa_to_graph(sequences: list[str]) -> Data:
    """
    Converts the sequences of an MSA to a PyTorch Geometric Data object.
    Node = one MSA column.
    Node features = amino-acid frequencies, entropy and gap ratio.
    Edges = links between neighbouring columns.
    """
    if not sequences or len(sequences) == 0:
        raise ValueError("the list of sequences is empty")

    num_cols = len(sequences[0])
    num_seqs = len(sequences)

    node_features = []
    for col_idx in range(num_cols):
        counts = np.zeros(len(AA_ALPHABET))
        for seq in sequences:
            char = seq[col_idx].upper() if col_idx < len(seq) else '-'
            counts[AA_TO_IDX.get(char, 20)] += 1

        freqs = counts / num_seqs
        non_zero = freqs[freqs > 0]
        entropy = -np.sum(non_zero * np.log2(non_zero)) if len(non_zero) > 0 else 0.0
        gap_ratio = freqs[AA_TO_IDX['-']]

        feat = np.append(freqs, [entropy, gap_ratio])
        node_features.append(feat)

    x = torch.tensor(np.array(node_features), dtype=torch.float32)

    edge_src, edge_dst = [], []
    for i in range(num_cols - 1):
        edge_src.extend([i, i + 1])
        edge_dst.extend([i + 1, i])

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    return Data(x=x, edge_index=edge_index)


class MSAGNNExtractor(nn.Module):
    """GNN that computes an embedding vector of the MSA."""
    def __init__(self, in_channels: int = 23, hidden_dim: int = 32, embedding_dim: int = 16):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        pooled = global_mean_pool(h, batch)
        return self.fc(pooled)