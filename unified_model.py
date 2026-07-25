"""
Milestone 2: Unified Neural EoS - the differentiable physics layer tying
GNN + GSML + PINNPure + PINNMix together and deriving P, Z, ln(phi_i)
via torch.autograd, all inside one computational graph (no CPU/GPU
round-trips).

Completes two gaps left open in the PI's original architecture sketch:

1. ln_phi was referenced but never computed. Implemented here using the
   EXACT approach already validated in Milestone 1's JAX implementation
   (03-computation/scripts/generate_synthetic_data.py): differentiate the
   TOTAL (extensive) Helmholtz potential N*a_res with respect to the
   mole-number vector N (not mole fractions directly), evaluated at
   N_total=1. This sidesteps the "z_1+z_2=1" constraint problem that a
   naive gradient w.r.t. z would hit, and is valid by the same
   homogeneous-function argument used in Milestone 1.

2. Converting the dimensionless Z back to absolute pressure needs BOTH
   T_c_mix and v_c_mix (v = v_r*v_c_mix, T = T_r*T_c_mix) - the original
   sketch's signature only had T_c_mix and P_c_mix, which isn't enough
   for this specific conversion. Fixed by requiring v_c_mix instead.

Both P/Z and ln_phi are validated in tests/test_unified_model.py against
the same two exact thermodynamic identities used to validate the JAX
implementation in Milestone 1:
    pure fluid:  ln(phi) = a_res + (Z-1) - ln(Z)
    mixture (Gibbs-Duhem consistency): sum_i(z_i * ln_phi_i) = a_res + (Z-1) - ln(Z)
"""

from __future__ import annotations

import torch
import torch.nn as nn

R_GAS = 8.31446261815324  # J/(mol*K)


class UnifiedNeuralEoS(nn.Module):
    def __init__(self, gnn: nn.Module, gsml: nn.Module, pinn_pure: nn.Module, pinn_mix: nn.Module):
        super().__init__()
        self.gnn = gnn
        self.gsml = gsml
        self.pinn_pure = pinn_pure
        self.pinn_mix = pinn_mix

    def compute_helmholtz_potential(self, T_r: torch.Tensor, v_r: torch.Tensor, z: torch.Tensor,
                                     h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor) -> torch.Tensor:
        """a_res = z_1*a_1 + z_2*a_2 + z_1*z_2*a_mix - guarantees exact
        pure-component limits by construction (z_2->0 kills both the
        a_2 term and the mixture cross term)."""
        a_1 = self.pinn_pure(T_r, v_r, h_1)
        a_2 = self.pinn_pure(T_r, v_r, h_2)
        a_mix = self.pinn_mix(T_r, v_r, z[:, 0:1], k_12)
        return z[:, 0:1] * a_1 + z[:, 1:2] * a_2 + z[:, 0:1] * z[:, 1:2] * a_mix

    def _total_helmholtz(self, N: torch.Tensor, T_r: torch.Tensor, V_r: torch.Tensor,
                          h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor) -> torch.Tensor:
        """Total (extensive) potential N_total * a_res(T_r, V_r/N_total, N/N_total),
        as a function of the mole-number vector N, holding the FIXED TOTAL
        (reduced) volume V_r constant - NOT the molar volume.

        BUG FIXED (2026-07-08): the initial translation from the Milestone 1
        JAX implementation passed v_r straight through as a fixed molar
        volume instead of recomputing v_r_effective = V_r/N_total inside this
        function. That silently changed what's held constant during the N-
        differentiation (molar volume instead of total volume), which broke
        the Euler-homogeneity identity this function exists to satisfy -
        caught via a Gibbs-Duhem consistency check that was off by ~0.03
        (verified to be a real bug, not floating-point noise, via finite-
        difference cross-checks of both individual derivatives before
        finding this root cause). At the point this is evaluated (N == z,
        N_total == 1), V_r numerically equals the molar v_r, so callers can
        pass v_r directly as V_r without any change at the call site - the
        fix is entirely inside this function's recomputation of v_r from
        V_r/N_total as N is perturbed."""
        N_total = N.sum(dim=1, keepdim=True)
        z = N / N_total
        v_r_effective = V_r / N_total
        a_res = self.compute_helmholtz_potential(T_r, v_r_effective, z, h_1, h_2, k_12)
        return N_total * a_res

    def compute_pressure_and_derivative(self, T_r: torch.Tensor, v_r: torch.Tensor, z: torch.Tensor,
                                         h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                                         T_c_mix: torch.Tensor, v_c_mix: torch.Tensor) -> dict:
        """Single source of truth for {a_res, Z, P, dP_dv_r} - both
        forward_properties and the Milestone 3b Newton volume corrector
        (flash_proxy.py) call this rather than each maintaining its own
        copy of the P/dP_dv_r formulas. This consolidation exists because
        an independent reimplementation of this formula (in the PI's
        Milestone 3b sketch) introduced a real bug: it wrote
        P_r = T_r/v_r - da_dv_r, omitting a T_r factor that must multiply
        da_dv_r too (verified by deriving from P = RT/v - RT*(da/dv) and
        non-dimensionalizing consistently, then confirmed numerically
        against this exact method - the buggy formula was off by ~0.26%
        at T_r=1.3 and would grow much larger at the sampled T_r extremes
        of 0.5/2.5). Reusing one method eliminates that class of bug by
        construction."""
        v_r = v_r.clone().requires_grad_(True)

        a_res = self.compute_helmholtz_potential(T_r, v_r, z, h_1, h_2, k_12)
        da_dv_r = torch.autograd.grad(a_res, v_r, grad_outputs=torch.ones_like(a_res),
                                       create_graph=True, retain_graph=True)[0]
        Z = 1.0 - v_r * da_dv_r

        v_abs = v_r * v_c_mix
        T_abs = T_r * T_c_mix
        P = Z * R_GAS * T_abs / v_abs

        d2a_dv_r2 = torch.autograd.grad(da_dv_r, v_r, grad_outputs=torch.ones_like(da_dv_r),
                                         create_graph=True, retain_graph=True)[0]
        dZ_dv_r = -da_dv_r - v_r * d2a_dv_r2
        dP_dv_r = R_GAS * T_abs / v_c_mix * (dZ_dv_r / v_r - Z / v_r**2)

        return {"a_res": a_res, "Z": Z, "P": P, "dP_dv_r": dP_dv_r, "v_r": v_r}

    def forward_properties(self, T_r: torch.Tensor, v_r: torch.Tensor, z: torch.Tensor,
                            h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                            T_c_mix: torch.Tensor, v_c_mix: torch.Tensor) -> dict:
        """Returns {a_res, Z, P, ln_phi, dP_dv_r} for a batch of (T_r, v_r, z) points."""
        pz = self.compute_pressure_and_derivative(T_r, v_r, z, h_1, h_2, k_12, T_c_mix, v_c_mix)
        a_res, Z, P, dP_dv_r, v_r = pz["a_res"], pz["Z"], pz["P"], pz["dP_dv_r"], pz["v_r"]

        # --- ln_phi: differentiate TOTAL Helmholtz w.r.t. mole numbers N,
        # evaluated at N_total=1 (N == z numerically) - see module docstring ---
        N = z.clone().requires_grad_(True)
        total_a = self._total_helmholtz(N, T_r, v_r, h_1, h_2, k_12)
        mu_res_over_RT = torch.autograd.grad(total_a, N, grad_outputs=torch.ones_like(total_a),
                                              create_graph=True, retain_graph=True)[0]
        # Z_safe: clamped BEFORE log, not masked after (same NaN-leak-avoidance
        # pattern as losses.py's l_data/masked_isofugacity_loss). FOUND
        # (2026-07-10, Milestone 5 first production Stage 2 run, see
        # decisions.log): once genuinely trained (not the near-random
        # smoke-test weights this was validated against previously), the
        # model can predict Z<=0 for real experimental conditions the
        # synthetic training distribution didn't cover well (observed
        # ~15% of vapor-branch points in the first real batch) - nothing
        # in Stage 1's loss explicitly forbids Z<=0 (L_stability only
        # penalizes positive dP/dv_r in single-phase regions, which is a
        # different constraint). torch.log(Z) with Z<=0 is undefined and
        # produces NaN/-inf that poisons the whole batch loss and every
        # parameter's gradient. Clamping to a small positive epsilon is a
        # numerical safety net, not a physics fix - the underlying Z<=0
        # prediction is still wrong and its cost is still felt through the
        # (now finite) P_bubble/isofugacity residual, same as any other
        # inaccurate prediction. A dedicated Z>0 physical penalty is a
        # candidate follow-up, not implemented here.
        Z_safe = torch.clamp(Z, min=1e-6)
        ln_phi = mu_res_over_RT - torch.log(Z_safe)  # broadcasts Z (batch,1) against (batch,2)

        return {"a_res": a_res, "Z": Z, "P": P, "ln_phi": ln_phi, "dP_dv_r": dP_dv_r}
