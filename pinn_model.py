"""
Milestone 2: PINN residual Helmholtz potential networks.

PINNPure(T_r, v_r, h_i) -> a_res_i : pure-component potential.
PINNMix(T_r, v_r, z_1, k_ij) -> a_res_mix : pairwise mixture excess term.

SiLU activations (not ReLU) are used throughout because the physics
layer takes SECOND-order derivatives of these networks' outputs
(mechanical stability d2a/dv2, isochoric heat capacity-related terms) -
ReLU's derivative is discontinuous (a step function) and its second
derivative is zero almost everywhere, which would make second-order
autograd degenerate. SiLU is smooth (C-infinity) and has a
well-behaved, non-degenerate second derivative everywhere.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PINNPure(nn.Module):
    def __init__(self, latent_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + latent_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, T_r: torch.Tensor, v_r: torch.Tensor, h_i: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([T_r, v_r, h_i], dim=1))


class PINNMix(nn.Module):
    def __init__(self, interaction_dim: int = 1, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + 1 + interaction_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, T_r: torch.Tensor, v_r: torch.Tensor, z_1: torch.Tensor, k_ij: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([T_r, v_r, z_1, k_ij], dim=1))
