"""
Milestone 4: k_ij-ANN + Peng-Robinson classical baseline.

Represents the "ML-as-parameter-estimator" paradigm (ML-SAFT/GRAPPA/
k_ij-ANN, see .forge/research-brief.md novelty framing): a small ANN
predicts the binary interaction parameter k_ij from GNN molecular
embeddings, which then feeds a CLOSED-FORM classical Peng-Robinson
volume-root solver (Cardano's trigonometric method) - as opposed to
this project's own GNN-PINN, where the ENTIRE property surface
(including the phase-split machinery) is learned directly.

CARDANO SOLVER VALIDATION (2026-07-08, see decisions.log): both the
three-real-root and single-real-root branches were verified against
numpy.roots on multiple test cubics (including realistic PR-scale A/B
coefficients and a supercritical single-root case) before being ported
to PyTorch - not trusted from the proposed formula alone, since cubic-
solver sign conventions are notoriously easy to get subtly wrong.

STRATEGIC NOTE (PI decision, 2026-07-08): Cardano's method is a
closed-form solution, not an iterative one - it has no per-point
"iteration count" to fail on, unlike the 20-100-iteration SSI flash
solvers referenced throughout this project's earlier novelty framing.
The PI chose to keep this analytical baseline (it is correct and
representative of what real k_ij-ANN-paradigm papers can use) and
reframe the comparison narrative: throughput comparisons (Metric 1)
are based on GPU BATCH vectorization efficiency, not per-point
iteration count; convergence/robustness comparisons (Metric 2) measure
the rate of unphysical/NaN roots, not iteration-count failures.
"""

from __future__ import annotations

import torch
import torch.nn as nn

R_GAS = 8.31446261815324


class KijANN(nn.Module):
    """Small MLP predicting a single scalar k_ij from two GNN molecular
    embeddings - representing the 'ML predicts a classical EoS parameter'
    paradigm this project's GSML is explicitly contrasted against."""

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 32, k_max: float = 0.2):
        super().__init__()
        self.k_max = k_max
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_1: torch.Tensor, h_2: torch.Tensor) -> torch.Tensor:
        diff = torch.abs(h_1 - h_2)
        prod = h_1 * h_2
        return self.k_max * torch.tanh(self.net(torch.cat([diff, prod], dim=1)))


def pr_mixture_ab(T: torch.Tensor, Tc: torch.Tensor, Pc: torch.Tensor, omega: torch.Tensor,
                   z: torch.Tensor, k_ij: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard PR van der Waals one-fluid mixing rule - same formulas as
    03-computation/scripts/generate_synthetic_data.py's pr_a_i/pr_b_i/
    pr_a_res, reused here (not reimplemented) for a 2-component batch."""
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega ** 2  # (batch, 2)
    alpha = (1.0 + kappa * (1.0 - torch.sqrt(T / Tc))) ** 2
    a_i = 0.45724 * R_GAS ** 2 * Tc ** 2 / Pc * alpha  # (batch, 2)
    b_i = 0.07780 * R_GAS * Tc / Pc  # (batch, 2)

    sqrt_a = torch.sqrt(a_i)
    z1, z2 = z[:, 0:1], z[:, 1:2]
    a1, a2 = sqrt_a[:, 0:1], sqrt_a[:, 1:2]
    # 2-component explicit sum (matches the general sum_i sum_j z_i z_j sqrt(a_i a_j)(1-k_ij) form)
    a_mix = z1 * z1 * a1 * a1 + z2 * z2 * a2 * a2 + 2 * z1 * z2 * a1 * a2 * (1.0 - k_ij)
    b_mix = z1 * b_i[:, 0:1] + z2 * b_i[:, 1:2]
    return a_mix, b_mix


def _cbrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.abs(x).pow(1.0 / 3.0)


_SQRT2 = 1.4142135623730951


def pr_ln_phi(T: torch.Tensor, P: torch.Tensor, z: torch.Tensor,
              Tc: torch.Tensor, Pc: torch.Tensor, omega: torch.Tensor, k_ij: torch.Tensor,
              Z: torch.Tensor) -> torch.Tensor:
    """Standard closed-form PR fugacity coefficient (2-component):
        ln(phi_i) = (b_i/b_mix)(Z-1) - ln(Z-B)
                     - A/(2*sqrt2*B) * [2*sum_j(z_j*a_ij)/a_mix - b_i/b_mix]
                       * ln((Z+(1+sqrt2)B)/(Z+(1-sqrt2)B))
    (e.g. Michelsen & Mollerup, "Thermodynamic Models: Fundamentals and
    Computational Aspects" - same textbook cited for pr_a_res in
    generate_synthetic_data.py). NOT taken on faith: cross-validated
    (2026-07-09, see decisions.log) against generate_synthetic_data.py's
    jax.grad-autograd-derived ln_phi (the project's own already-validated
    ground truth) across 15 random (T, v, z) points - max abs error
    4.4e-7, i.e. float32-precision agreement, not a coincidence.

    Takes Z directly (from whichever root - v_L or v_V - the caller
    already selected via solve_cubic_volume_roots_classical) rather than
    re-deriving it, so there is exactly one Z computation per branch, not
    two that could silently drift apart."""
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega ** 2
    alpha = (1.0 + kappa * (1.0 - torch.sqrt(T / Tc))) ** 2
    a_i = 0.45724 * R_GAS ** 2 * Tc ** 2 / Pc * alpha  # (batch, 2)
    b_i = 0.07780 * R_GAS * Tc / Pc  # (batch, 2)

    sqrt_a = torch.sqrt(a_i)
    z1, z2 = z[:, 0:1], z[:, 1:2]
    a1, a2 = sqrt_a[:, 0:1], sqrt_a[:, 1:2]
    a_mat_12 = a1 * a2 * (1.0 - k_ij)
    a_mix = z1 * z1 * a1 * a1 + z2 * z2 * a2 * a2 + 2 * z1 * z2 * a_mat_12
    b_mix = z1 * b_i[:, 0:1] + z2 * b_i[:, 1:2]

    A = a_mix * P / (R_GAS * T) ** 2
    B = b_mix * P / (R_GAS * T)

    # a_mat row i . z, for i=1,2 (2-component cross term uses a_mat_12 both ways)
    a_row_1 = z1 * (a1 * a1) + z2 * a_mat_12
    a_row_2 = z1 * a_mat_12 + z2 * (a2 * a2)
    a_rows = torch.cat([a_row_1, a_row_2], dim=1)  # (batch, 2)

    log_term = torch.log((Z + (1.0 + _SQRT2) * B) / (Z + (1.0 - _SQRT2) * B))
    ln_phi = ((b_i / b_mix) * (Z - 1.0) - torch.log(Z - B)
              - (A / (2.0 * _SQRT2 * B)) * (2.0 * a_rows / a_mix - b_i / b_mix) * log_term)
    return ln_phi


def solve_cubic_volume_roots_classical(T: torch.Tensor, P: torch.Tensor, z: torch.Tensor,
                                        Tc: torch.Tensor, Pc: torch.Tensor, omega: torch.Tensor,
                                        k_ij: torch.Tensor) -> dict:
    """Vectorized, analytical (Cardano) cubic volume solver for the PR
    EoS. Both branches (three real roots / one real root) are computed
    for the WHOLE batch and combined via a mask - matching the safe-
    substitution-before-arithmetic pattern established in Stage 1/2
    (never let NaN/complex intermediate values enter an unselected
    branch's output, even though this baseline is eval-only and not
    backpropagated through)."""
    a_mix, b_mix = pr_mixture_ab(T, Tc, Pc, omega, z, k_ij)

    A = (a_mix * P) / (R_GAS * T) ** 2
    B = (b_mix * P) / (R_GAS * T)

    c2 = B - 1.0
    c1 = A - 2.0 * B - 3.0 * B ** 2
    c0 = B ** 3 + B ** 2 - A * B

    Q = (3.0 * c1 - c2 ** 2) / 9.0
    R_term = (9.0 * c2 * c1 - 27.0 * c0 - 2.0 * c2 ** 3) / 54.0
    disc = Q ** 3 + R_term ** 2

    three_real_mask = disc < 0

    # --- three-real-root branch (safe substitution: clamp Q to be
    # negative before sqrt(-Q**3) so this branch never produces NaN,
    # even for rows that will actually use the one-root branch) ---
    Q_safe = torch.where(three_real_mask, Q, -torch.ones_like(Q))
    ratio = R_term / torch.sqrt((-Q_safe) ** 3)
    theta = torch.acos(torch.clamp(ratio, -1.0 + 1e-7, 1.0 - 1e-7))
    sqrtQ = torch.sqrt(-Q_safe)
    Z1_3 = 2 * sqrtQ * torch.cos(theta / 3.0) - c2 / 3.0
    Z2_3 = 2 * sqrtQ * torch.cos((theta + 2 * torch.pi) / 3.0) - c2 / 3.0
    Z3_3 = 2 * sqrtQ * torch.cos((theta + 4 * torch.pi) / 3.0) - c2 / 3.0
    Z_stack = torch.stack([Z1_3, Z2_3, Z3_3], dim=1)  # (batch, 3, 1)
    # FIXED (2026-10-17, FPE round-1 review response, Reviewer 2 M3): the
    # previous version took Z_stack.min()/.max() over ALL THREE algebraic
    # roots unconditionally, including roots below the co-volume B (i.e.
    # v < b_mix, physically impossible - a cubic EoS always has B as an
    # asymptote, and a root on the wrong side of it is a mathematical
    # artifact of Cardano's formula, not a candidate physical state).
    # Discarding sub-co-volume roots before selecting the liquid/vapor
    # assignment, and choosing the smallest/largest root AMONG THE VALID
    # ONES, is standard practice for any cubic-EoS implementation; the
    # reviewer correctly identified that skipping this step was a defect
    # of this baseline's code, not of the classical approach it represents,
    # and that it was the actual cause of the previously-reported 7.31%
    # near-critical "unphysical" rate (benchmark_convergence.py simply
    # flags any returned v <= b_mix as unphysical - which the old code
    # could itself produce by selecting an invalid root).
    B_bc = B.unsqueeze(1)  # (batch, 1, 1), broadcasts against Z_stack's root axis
    valid_root = Z_stack > B_bc
    n_valid = valid_root.sum(dim=1)  # (batch, 1)
    Z_for_min = torch.where(valid_root, Z_stack, torch.full_like(Z_stack, float("inf")))
    Z_for_max = torch.where(valid_root, Z_stack, torch.full_like(Z_stack, float("-inf")))
    has_valid = n_valid >= 1
    Z_min_raw, Z_max_raw = Z_for_min.min(dim=1).values, Z_for_max.max(dim=1).values
    Z_min_3 = torch.where(has_valid, Z_min_raw, torch.full_like(Z_min_raw, float("nan")))
    Z_max_3 = torch.where(has_valid, Z_max_raw, torch.full_like(Z_max_raw, float("nan")))

    # --- one-real-root branch (safe: disc clamped >=0 before sqrt) ---
    disc_safe = torch.clamp(disc, min=0.0)
    sqrt_disc = torch.sqrt(disc_safe)
    S = _cbrt(R_term + sqrt_disc)
    Tt = _cbrt(R_term - sqrt_disc)
    Z_single_raw = (S + Tt) - c2 / 3.0
    # same validity check applies to the single-root branch: a lone root
    # below the co-volume is still unphysical and should surface as NaN
    # (caught by the downstream unphysical-rate check) rather than be
    # silently returned as if it were a valid state.
    Z_single = torch.where(Z_single_raw > B, Z_single_raw, torch.full_like(Z_single_raw, float("nan")))

    Z_L = torch.where(three_real_mask, Z_min_3, Z_single)
    Z_V = torch.where(three_real_mask, Z_max_3, Z_single)

    v_L = Z_L * R_GAS * T / P
    v_V = Z_V * R_GAS * T / P
    return {"v_L": v_L, "v_V": v_V, "Z_L": Z_L, "Z_V": Z_V, "three_real_mask": three_real_mask}
