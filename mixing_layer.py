"""
Milestone 2: Graph-Structured Mixing Layer (GSML).

Maps two latent molecular embeddings h_i, h_j to a bounded, symmetric
binary interaction parameter k_ij, matching PR's van der Waals one-fluid
mixing rule's own k_ij role (a_mix = sum_i sum_j z_i z_j sqrt(a_i a_j)
(1 - k_ij)) - see 02-methodology/governing-equations.md.

Symmetry is guaranteed by construction: the input features |h_i - h_j|
and h_i*h_j are both symmetric under exchanging i and j, so the MLP
(a pure function of these features) necessarily produces k_ij == k_ji.
Diagonal-zero (k_ii = 0) is enforced by the caller for i==j (no mixing
term exists for a pure fluid in the a_res decomposition, so this case
is never actually invoked during real use - included here only for
interface completeness / testing).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GraphStructuredMixingLayer(nn.Module):
    def __init__(self, latent_dim: int = 32, interaction_dim: int = 1, k_max: float = 0.2):
        super().__init__()
        self.k_max = k_max
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim), nn.ReLU(), nn.Linear(latent_dim, interaction_dim)
        )

    def forward(self, h_i: torch.Tensor, h_j: torch.Tensor, is_same_fluid: bool = False) -> torch.Tensor:
        if is_same_fluid:
            return torch.zeros((h_i.size(0), 1), device=h_i.device)

        diff = torch.abs(h_i - h_j)
        prod = h_i * h_j
        sym_feat = torch.cat([diff, prod], dim=1)  # symmetric under i<->j swap

        k_ij_raw = self.mlp(sym_feat)
        return self.k_max * torch.tanh(k_ij_raw)
