"""
Milestone 3b: Direct Flash Proxy + 1-step Newton volume corrector.

Finds the liquid/vapor molar volumes v^L, v^V at a target EXPERIMENTAL
pressure P_exp (needed for Stage 2's isofugacity loss, since the neural
EoS is density-explicit and cannot be inverted analytically).

CORRECTED (2026-07-08, see decisions.log) from the PI's original sketch:
the proposed Newton step used P_net_r = T_r/v_r - da_dv_r and
dP_dv_r = -T_r/v_r**2 - d2a_dv_r2, both missing a T_r factor that must
multiply the potential-derivative term (verified by deriving the
reduced-pressure relation from P=RT/v-RT*(da/dv) and confirming
numerically against UnifiedNeuralEoS's already-validated absolute-P
computation - the buggy formula was off by ~0.26% at T_r=1.3, growing
larger at the sampled T_r extremes of 0.5/2.5).

Rather than fix a second, independent formula, the Newton step here
calls UnifiedNeuralEoS.compute_pressure_and_derivative directly - the
SAME method forward_properties uses - so there is exactly one
implementation of the P/dP_dv_r physics, not two that can drift apart.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DirectVolumeProxy(nn.Module):
    """Predicts initial (log) reduced volume guesses for the liquid and
    vapor phases from (T_r, P_r, z, h_1, h_2). Trained separately (see
    train_flash_proxy.py) on the ALREADY-GENERATED Stage 1 synthetic
    dataset, inverting its (T_r, v_r, z) -> P mapping into a
    (T_r, P_r, z) -> v_r supervised regression - no new data generation
    needed."""

    def __init__(self, latent_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + 1 + latent_dim * 2, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 2),  # [log(v_r_liquid), log(v_r_vapor)]
        )

    def forward(self, T_r: torch.Tensor, P_r: torch.Tensor, z: torch.Tensor,
                h_1: torch.Tensor, h_2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.cat([T_r, P_r, z[:, 0:1], h_1, h_2], dim=1)
        log_v_roots = self.net(inputs)
        v_r_L = torch.exp(log_v_roots[:, 0:1])
        v_r_V = torch.exp(log_v_roots[:, 1:2])
        return v_r_L, v_r_V


V_R_CLAMP_MIN = 1e-2
V_R_CLAMP_MAX = 1e3


def solve_volume_1step(eos_model, T_r: torch.Tensor, P_exp: torch.Tensor, z: torch.Tensor,
                        h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                        T_c_mix: torch.Tensor, v_c_mix: torch.Tensor, v_r_0: torch.Tensor) -> torch.Tensor:
    """One corrective Newton-Raphson step toward the ABSOLUTE experimental
    pressure P_exp (Pa), starting from initial guess v_r_0. Reuses
    UnifiedNeuralEoS.compute_pressure_and_derivative - see module
    docstring for why this must not be a second, independent formula.

    CLAMPED (2026-07-10, Milestone 5 production run, see decisions.log):
    found via the FIRST real (non-smoke-test) Stage 2 run using the
    actually-trained Stage 1 model - the vapor branch's Newton step
    overshot to v_r in [-148, +157] for some real experimental points
    (a classic Newton-method failure mode: dP_dv_r is very flat/near-zero
    in the dilute-vapor region the proxy's initial guess sometimes lands
    in for a genuinely-trained, physically-nontrivial P(v) surface - this
    never showed up in earlier smoke tests, which used untrained/near-
    random models whose flat response surfaces happened not to trigger
    it). A negative or wildly large v_r then produces NaN in ln_phi
    (via log(Z) with Z<=0) two calls downstream in forward_properties,
    silently propagating into training loss and gradients. Clamped to
    [1e-2, 1e3] - generously wide relative to the actual v_r range
    present in the synthetic training data (~0.08-430 across the full
    56-fluid roster, verified empirically from synthetic_pr.h5) so this
    never distorts a legitimate correction, only catches genuine
    Newton-overshoot pathologies. This is a numerical safety net for a
    known limitation of the one-step (non-iterative) Newton design, not
    a fix to the design itself - a point genuinely far from a good
    initial guess still gets a physically-clamped but not necessarily
    ACCURATE corrected volume; the isofugacity/pressure loss terms still
    penalize that mismatch during training, same as they would for any
    other imperfect prediction."""
    pz = eos_model.compute_pressure_and_derivative(T_r, v_r_0, z, h_1, h_2, k_12, T_c_mix, v_c_mix)
    P_hat, dP_dv_r = pz["P"], pz["dP_dv_r"]
    v_r_1 = v_r_0 - (P_hat - P_exp) / dP_dv_r
    v_r_1 = torch.clamp(v_r_1, min=V_R_CLAMP_MIN, max=V_R_CLAMP_MAX)
    return v_r_1


def solve_volume_nstep_differentiable(eos_model, T_r: torch.Tensor, P_exp: torch.Tensor, z: torch.Tensor,
                                       h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                                       T_c_mix: torch.Tensor, v_c_mix: torch.Tensor, v_r_0: torch.Tensor,
                                       n_steps: int = 1) -> torch.Tensor:
    """Training-time counterpart to solve_volume_nstep, added
    2026-07-27 in response to peer_review_report.md point 2.9: Stage 2
    training previously used exactly one Newton step
    (solve_volume_1step) while evaluation used a fixed K=10
    (solve_volume_nstep), so the isofugacity/P_bubble loss was optimized
    against an off-equilibrium, less-converged volume than the one
    every reported accuracy number is actually measured at. This
    function lets Stage 2 training use the SAME number of correction
    steps as evaluation.

    Deliberately does NOT detach between steps (unlike
    solve_volume_nstep, which must detach to bound eval-time memory at
    batch sizes up to 100,000): Stage 2's batch size is 128, so
    retaining the graph across a handful of steps is cheap, and an
    undetached chain is exactly what's needed for the loss gradient to
    reach the proxy's parameters through every step, not just the last
    one - severing that chain (as plain detach-between-steps would)
    would silently stop training the proxy through the correction
    process at all.

    Also deliberately omits solve_volume_nstep's monotone-decrease
    safeguard (the per-point argmin-over-iterations selection): that
    safeguard is a non-differentiable, evaluation-only device for
    picking the best of several already-computed iterates, with no
    natural differentiable analogue, and Stage 2's Huber loss + global
    gradient-norm clipping already exist to bound the influence of any
    single outlier point during training."""
    v_r = v_r_0
    for _ in range(n_steps):
        v_r = solve_volume_1step(eos_model, T_r, P_exp, z, h_1, h_2, k_12, T_c_mix, v_c_mix, v_r)
    return v_r


def solve_volume_nstep(eos_model, T_r: torch.Tensor, P_exp: torch.Tensor, z: torch.Tensor,
                        h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                        T_c_mix: torch.Tensor, v_c_mix: torch.Tensor, v_r_0: torch.Tensor,
                        n_steps: int = 1) -> torch.Tensor:
    """Investigation (2026-07-18, see decisions.log): tests whether
    additional Newton-Raphson iterations, applied only at evaluation
    time against already-trained checkpoints (never used during
    training, which remains fixed at 1 step throughout this work, so
    the reported Stage 2 training protocol is unchanged), close any of
    the remaining absolute-pressure gap now that the liquid-branch
    density fix (Section 3.4 of the manuscript) has already corrected
    which density regime each step starts from.

    A per-point monotone-decrease safeguard was added after the first
    version of this function (plain repeated Newton steps, no
    safeguard) was found to behave very differently across the real
    dataset: it drove the MEDIAN absolute pressure error toward zero
    (194% at 1 step down to 6% at 5 steps) while making the MEAN
    dramatically worse (up to tens of millions of percent), traced to a
    small, already-identified subset of very-low-target-pressure points
    (Section 3.3's outlier group) where the iteration converges
    confidently to a different, spurious root rather than failing to
    converge at all - repeated steps make these points more wrong, not
    less. The safeguard tracks the absolute pressure residual at each
    step and freezes a point's volume at the last step where its
    residual still decreased, so a point that starts diverging keeps
    whichever iterate was best rather than the final (possibly much
    worse) one; this is a standard damped/monitored Newton safeguard,
    not a new formula, and n_steps=1 reproduces the original one-step
    behavior exactly regardless of the safeguard.

    Each iterate is detached before being fed into the next step. This
    is safe because compute_pressure_and_derivative clones its v_r
    input and re-enables requires_grad internally for its own
    double-backward trick (unified_model.py), so detaching the input
    does not break that mechanism - it only prevents the autograd graph
    from chaining across iterations. A first version without this
    detach retained one graph spanning all n_steps iterations, which
    exhausted 8GB of GPU memory at the M=100,000 batch size used by
    benchmark_throughput.py; this function is only ever called at
    evaluation time (never inside stage2_loss/training, which remains
    fixed at 1 step throughout this work), so no training gradient is
    lost by detaching between steps."""
    # NOTE: deliberately NOT wrapped in torch.no_grad() - see
    # benchmark_throughput.py's _time_it docstring and ensemble_evaluator.py's
    # module docstring: compute_pressure_and_derivative needs grad tracking
    # enabled internally (a double-backward trick) even when its output is
    # only used for a residual comparison, never passed to .backward() here.
    v_r = v_r_0
    v_r_best = v_r_0
    pz0 = eos_model.compute_pressure_and_derivative(T_r, v_r_0, z, h_1, h_2, k_12, T_c_mix, v_c_mix)
    resid_best = (pz0["P"] - P_exp).abs().detach()
    for _ in range(n_steps):
        v_r = solve_volume_1step(eos_model, T_r, P_exp, z, h_1, h_2, k_12, T_c_mix, v_c_mix, v_r).detach()
        pz = eos_model.compute_pressure_and_derivative(T_r, v_r, z, h_1, h_2, k_12, T_c_mix, v_c_mix)
        resid = (pz["P"] - P_exp).abs().detach()
        improved = resid < resid_best
        v_r_best = torch.where(improved, v_r, v_r_best).detach()
        resid_best = torch.where(improved, resid, resid_best)
    return v_r_best
