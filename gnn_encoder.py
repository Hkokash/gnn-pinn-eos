"""
Milestone 2: GNN molecular graph encoder.

Maps a molecular graph (26-dim node features, 10-dim edge features - see
02-methodology/methodology-report.md for the exact feature definitions,
including E/Z bond-stereo and chiral-tag descriptors) to a fixed-size
latent embedding h_i via GINEConv (Graph Isomorphism Network with Edge
features - Hu et al., "Strategies for Pre-training Graph Neural
Networks", ICLR 2020), which propagates edge embeddings directly into
node updates:

    h_v^(t+1) = MLP^(t)( (1+eps)*h_v^(t) + sum_{w in N(v)} ReLU(h_w^(t) + e_vw) )

Edge features are projected to the same dimensionality as node features
BEFORE being passed to GINEConv (rather than passing edge_dim to
GINEConv's constructor) - both approaches are valid; this one keeps the
projection explicit and visible.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

NODE_DIM = 26
EDGE_DIM = 10


class GNNEncoder(nn.Module):
    def __init__(self, node_dim: int = NODE_DIM, edge_dim: int = EDGE_DIM, latent_dim: int = 32):
        super().__init__()
        self.edge_proj = nn.Linear(edge_dim, latent_dim)
        self.node_proj = nn.Linear(node_dim, latent_dim)

        self.conv1 = GINEConv(
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim))
        )
        self.conv2 = GINEConv(
            nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim))
        )

        self.fc = nn.Linear(latent_dim * 2, latent_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                batch: torch.Tensor) -> torch.Tensor:
        h_node = self.node_proj(x)
        h_edge = self.edge_proj(edge_attr)

        h_node = torch.relu(self.conv1(h_node, edge_index, h_edge))
        h_node = torch.relu(self.conv2(h_node, edge_index, h_edge))

        pool_mean = global_mean_pool(h_node, batch)
        pool_max = global_max_pool(h_node, batch)
        h_pooled = torch.cat([pool_mean, pool_max], dim=1)

        return self.fc(h_pooled)
