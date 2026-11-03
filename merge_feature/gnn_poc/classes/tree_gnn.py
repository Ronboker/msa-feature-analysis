
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data


def tree_to_graph(tree) -> Data:
    """
    Converts a phylogenetic tree (UnrootedTree / NJ tree) to a PyTorch Geometric Data object.
    Nodes = leaves and internal nodes.
    Node features = degree, is it a leaf, distance from the anchor, share of the leaves below it.
    Edges = the tree branches, with weight 1 / (1 + branch length).
    """
    # UnrootedTree keeps its nodes in `all_nodes`; each Node exposes its neighbours
    # (children + father) with branch lengths through get_adj().
    nodes = tree.all_nodes
    if not nodes:
        raise ValueError("tree has no nodes")

    node_to_idx = {id(node): i for i, node in enumerate(nodes)}
    n_leaves = max(len(tree.keys), 1)

    # distance (sum of branch lengths) of every node from the anchor, by BFS
    dist_from_anchor = {id(tree.anchor): 0.0}
    queue = [tree.anchor]
    while queue:
        node = queue.pop()
        for adj in node.get_adj():
            if id(adj['node']) not in dist_from_anchor:
                dist_from_anchor[id(adj['node'])] = dist_from_anchor[id(node)] + float(adj['dist'])
                queue.append(adj['node'])

    node_features = []
    edge_src, edge_dst = [], []
    edge_weights = []

    for node in nodes:
        adj = node.get_adj()
        degree = float(len(adj))
        is_leaf = 1.0 if len(node.children) == 0 else 0.0
        depth = dist_from_anchor.get(id(node), 0.0)
        leaf_fraction = len(node.keys) / n_leaves  # share of the leaves below this node

        node_features.append([degree, is_leaf, depth, leaf_fraction])

        for a in adj:
            if id(a['node']) in node_to_idx:
                edge_src.append(node_to_idx[id(node)])
                edge_dst.append(node_to_idx[id(a['node'])])
                # GCN treats a larger weight as a stronger link, so a short branch = strong link
                edge_weights.append(1.0 / (1.0 + float(a['dist'])))

    x = torch.tensor(node_features, dtype=torch.float32)
    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_weight = torch.tensor(edge_weights, dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_weight)


class TreeGNNExtractor(nn.Module):
    """GNN that computes an embedding vector of the phylogenetic tree."""
    def __init__(self, in_channels: int = 4, hidden_dim: int = 32, embedding_dim: int = 16):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor | None = None, batch: torch.Tensor | None = None) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index, edge_weight=edge_weight))
        h = F.relu(self.conv2(h, edge_index, edge_weight=edge_weight))
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        pooled = global_mean_pool(h, batch)
        return self.fc(pooled)