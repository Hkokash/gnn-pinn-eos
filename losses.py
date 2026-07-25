"""
Milestone 3: Stage 1 (synthetic pretraining) loss functions.

Corrected (2026-07-08, see decisions.log) from the PI's original sketch
in two ways:
  1. L_stability now gates by the `is_single_phase` label (from the
     synthetic dataset - see 03-computation/scripts/generate_synthetic_data.py)
     rather than penalizing positive dP/dv everywhere. Positive dP/dv in
     the genuine two-phase/spinodal region is physically expected (the
     unstable branch of the van der Waals loop), not an error - penalizing
     it there would push the model toward an unphysical monotonic P(v)
     surface and waste a label generated specifically for this purpose.
  2. L_ideal samples v_inf = 1e5 * v_c_mix (matching the original
     governing-equations.md specification and Milestone 1's JAX
     implementation), not 1e5 * b_mix as newly proposed - kept consistent
     with what's already implemented elsewhere rather than introducing a
     second, different "very large volume" reference constant.

UPDATED (2026-07-10, Milestone 5, see decisions.log): l_data's three data
terms (a_res, Z, ln_phi) and l_ideal_gas now use Huber loss (delta=1.0)
instead of raw MSE - PI-directed, to eliminate the intermittent train-loss
spikes observed during the real Stage 1 production run (train_loss up to
~2.4e5 despite smooth val_loss - see decisions.log for the diagnosis:
the same outlier-domination mechanism found and fixed in Stage 2's
P_bubble/isofugacity terms, most likely the fixed v_r_inf=1e5 asymptotic
probe being an out-of-distribution input to an otherwise-unconstrained
PINN mid-training). l_stability deliberately KEEPS its MSE-style squared-
ReLU form (PI-directed, to preserve it as a hard inequality-violation
penalty rather than a robust data-fit residual - these are different
roles). NOTE: v_r_inf is still exactly 1e5 (reduced volume, dimensionless -
equivalent to 1e5*v_c_mix in absolute terms), NOT 1e5*b_mix - a directive
justification text describing it as "v_inf = 1e5 * b_mix" was not
followed, since that specific value was already proposed and rejected
once before (see point 2 above); only the loss FUNCTIONAL FORM changed
here, not this already-validated reference point.

DIAGNOSED FURTHER (2026-07-18, see decisions.log): Huber alone did not
fully eliminate the spikes - real production logs generated AFTER the
2026-07-10 Huber fix (03-computation/results/ensemble_production.log,
member0 Stage 1, epoch 19) still show train_loss=1.014892e+07 against a
val_loss of 5.99. Root cause: Huber bounds a term's per-element GRADIENT
beyond delta, but its VALUE still grows linearly, unboundedly, with the
residual magnitude, and the epoch-mean LOGGED train_loss is a mean over
all batches, so one rare pathological batch (PINNPure/PINNMix's raw
nn.Linear output head, with no bounding activation, occasionally
extrapolating an enormous value at the v_r_inf=1e5 asymptotic probe -
~10,000x any v_r seen in training) can dominate that epoch's printed
number even though the actual optimization is unaffected.

TRIED AND REJECTED (2026-07-18): clamping a_res_hat/Z_hat/ln_phi_hat/
a_res_inf to a generous physically-grounded range BEFORE the Huber call
(the real ground-truth ranges, measured directly from
03-computation/data/synthetic_pr.h5, are a_res in [-8.57, 3.12], Z in
[1.6e-5, 48.9], ln_phi in [-29.0, 103.6]). A real retrain with this
change (03-computation/results/stage1_production_v2fix.log, first
attempt) showed the ideal-gas term pinned at EXACTLY 49.5 - Huber's
value at the clamp boundary with delta=1 - for all 50 epochs, never
improving, whereas the original unclamped run converged this same term
to 0.006 by epoch 50. Clamping the value before Huber makes the
gradient of the clamp itself exactly zero past the boundary, so once
a_res_inf exceeds the clamp the network receives no further corrective
signal at all - permanently disabling the physical a_res->0 constraint
rather than merely bounding a rare batch's contribution. This is worse
than the original spiky-but-converging behavior and was reverted.
Gradient-norm clipping (max_norm=1.0, train_stage1.py/train_stage2.py)
already keeps the actual optimization trajectory safe from these rare
batches - that's why val_loss stayed smooth even in spiking epochs in
the ORIGINAL unclamped run - so the real fix belongs in how the epoch's
train_loss is SUMMARIZED for logging/plotting, not in the loss function
fed to backward(): train_stage1.py/train_stage2.py now report the
per-epoch MEDIAN of batch losses (see their train_*_epoch docstrings)
rather than the mean, which is robust to the same rare single-batch
extrapolation event without touching the gradient the optimizer
actually sees.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

R_GAS_STAB = 8.31446261815324  # J/(mol*K) - matches unified_model.py's R_GAS exactly


def l_data(a_res_hat: torch.Tensor, a_res_gt: torch.Tensor,
           Z_hat: torch.Tensor, Z_gt: torch.Tensor,
           ln_phi_hat: torch.Tensor, ln_phi_gt: torch.Tensor,
           w_a: float = 1.0, w_Z: float = 1.0, w_phi: float = 1.0,
           huber_delta: float = 1.0) -> torch.Tensor:
    """NOTE: ln_phi_gt contains NaN padding for pure-fluid rows (only 1 of
    2 component slots is a real value - see generate_synthetic_data.py's
    write_hdf5 docstring). Naively averaging over these would poison the
    entire batch loss with NaN (found during Stage 1 smoke-test debugging,
    2026-07-08) - masked out here so the loss is computed only over
    genuinely valid (non-padded) ln_phi entries.

    IMPORTANT: replace NaN with a safe placeholder BEFORE any arithmetic,
    not after via torch.where on the squared-error result. torch.where's
    backward pass computes gradients for BOTH branches and multiplies by
    the mask - but 0 * NaN = NaN in IEEE float, not 0, so a NaN produced
    in the "unselected" branch leaks through during backprop even though
    the forward value looked correctly masked. This was found and fixed
    during Stage 1 debugging (2026-07-08): the first attempt at this mask
    used torch.where AFTER squaring, and produced NaN gradients in 30/32
    parameter tensors despite a perfectly finite forward loss value.

    All three terms use Huber (delta=1.0), not raw MSE (2026-07-10, PI
    directive - see decisions.log): bounds each term's per-point gradient
    contribution so outlier points (near-critical/near-degenerate states,
    of which a 1.5M-point LHS-sampled dataset will always contain some)
    can't dominate a batch's gradient direction the same way a handful of
    low-P experimental points destabilized Stage 2 before its own Huber
    fix - same mechanism, applied preemptively here rather than reactively."""
    ln_phi_gt_safe = torch.where(torch.isnan(ln_phi_gt), torch.zeros_like(ln_phi_gt), ln_phi_gt)
    valid_mask = ~torch.isnan(ln_phi_gt)
    ln_phi_huber_elem = F.huber_loss(ln_phi_hat, ln_phi_gt_safe, delta=huber_delta,
                                      reduction="none") * valid_mask.float()
    ln_phi_term = ln_phi_huber_elem.sum() / valid_mask.sum().clamp(min=1)

    return (w_a * F.huber_loss(a_res_hat, a_res_gt, delta=huber_delta)
            + w_Z * F.huber_loss(Z_hat, Z_gt, delta=huber_delta)
            + w_phi * ln_phi_term)


def l_stability(dP_dv_r: torch.Tensor, is_single_phase: torch.Tensor, T_c_mix: torch.Tensor,
                 v_c_mix: torch.Tensor, w_stab: float = 1.0) -> torch.Tensor:
    """Penalize positive dP/dv_r ONLY where the ground-truth label says
    the state is single-phase (is_single_phase=True). Two-phase/spinodal
    states are allowed to have positive dP/dv without penalty.

    FOUND AND FIXED (2026-07-18, see decisions.log): dP_dv_r
    (unified_model.py's forward_properties) is computed in ABSOLUTE units
    (R_GAS * T_abs / v_c_mix * (...)), unlike every other Stage 1 loss
    term (a_res, Z, ln_phi), which are all dimensionless/reduced. Since
    T_abs and v_c_mix vary by orders of magnitude across the 56-fluid
    synthetic set, this term's natural scale varies enormously
    fluid-to-fluid - a real dimensional-consistency bug, not just an
    outlier-robustness gap, and the actual root cause of this term
    contributing val_loss spikes up to 7.04e5 (03-computation/results/
    stage1_production_v2fix.log, epoch 2, first retrain attempt after
    the a_res/Z/ln_phi clamps above still left this term unbounded).
    Fixed by non-dimensionalizing dP_dv_r with the same characteristic
    pressure scale (R_GAS * T_c_mix / v_c_mix) used implicitly everywhere
    else in this reduced-variable formulation, before the ReLU/square -
    this is a genuine methodological correction (the term is now
    evaluated in the same reduced units as the rest of Stage 1's
    objective), not merely a value clamp. The result is still an
    unbounded-above squared-hinge penalty (preserving its role as a hard
    inequality-violation term, not a robust data-fit term - PI directive,
    see module docstring), it is simply no longer measured in a unit
    system that varies by orders of magnitude between fluids."""
    P_scale = R_GAS_STAB * T_c_mix / v_c_mix
    dP_dv_r_reduced = dP_dv_r / P_scale
    violation = torch.relu(dP_dv_r_reduced) * is_single_phase.float()
    return w_stab * torch.mean(violation ** 2)


def l_ideal_gas(model, T_r: torch.Tensor, z: torch.Tensor, h_1: torch.Tensor, h_2: torch.Tensor,
                k_12: torch.Tensor, w_ideal: float = 1.0, huber_delta: float = 1.0) -> torch.Tensor:
    """a_res -> 0 as v -> infinity. Sampled at v_r_inf = 1e5 (an
    astronomically large reduced volume regardless of the specific
    fluid's v_c_mix, since v_r is already normalized) - NOT changed here,
    see module docstring: only the loss form (Huber, not MSE) changed.

    Huber (2026-07-10, PI directive): this term is the leading suspect for
    Stage 1's observed train-loss spikes (see decisions.log) - v_r_inf=1e5
    is a fixed, extreme, out-of-training-distribution input to an
    otherwise-unconstrained PINN MLP, which can transiently produce large
    a_res_inf outputs for certain mid-training weight states. Huber caps
    this term's gradient contribution the same way it now caps Stage 2's
    P_bubble/isofugacity terms."""
    v_r_inf = torch.full_like(T_r, 1e5)
    a_res_inf = model.compute_helmholtz_potential(T_r, v_r_inf, z, h_1, h_2, k_12)
    return w_ideal * F.huber_loss(a_res_inf, torch.zeros_like(a_res_inf), delta=huber_delta)


def stage1_loss(model, T_r: torch.Tensor, v_r: torch.Tensor, z: torch.Tensor,
                 h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                 T_c_mix: torch.Tensor, v_c_mix: torch.Tensor,
                 a_res_gt: torch.Tensor, Z_gt: torch.Tensor, ln_phi_gt: torch.Tensor,
                 is_single_phase: torch.Tensor,
                 lambda_data: float = 1.0, lambda_phys: float = 1.0, lambda_reg: float = 0.1,
                 weights: dict | None = None) -> tuple[torch.Tensor, dict]:
    w = weights or {}
    out = model.forward_properties(T_r, v_r, z, h_1, h_2, k_12, T_c_mix, v_c_mix)

    data_loss = l_data(out["a_res"], a_res_gt, out["Z"], Z_gt, out["ln_phi"], ln_phi_gt,
                        w.get("w_a", 1.0), w.get("w_Z", 1.0), w.get("w_phi", 1.0))
    stability_loss = l_stability(out["dP_dv_r"], is_single_phase, T_c_mix, v_c_mix, w.get("w_stab", 1.0))
    ideal_loss = l_ideal_gas(model, T_r, z, h_1, h_2, k_12, w.get("w_ideal", 1.0))

    # NOTE: lambda_reg has no separate term here - L2 weight regularization
    # is already handled by AdamW's weight_decay in the optimizer (train_stage1.py),
    # so an additional explicit L_reg term here would double-count it.
    total = lambda_data * data_loss + lambda_phys * (stability_loss + ideal_loss)
    breakdown = {
        "data": data_loss.item(), "stability": stability_loss.item(),
        "ideal": ideal_loss.item(), "total": total.item(),
    }
    return total, breakdown


# ---------------------------------------------------------------------
# Milestone 3b/Stage 2: Direct Flash Proxy branch-splitting + masked
# isofugacity loss.
# ---------------------------------------------------------------------

def proxy_branch_loss(log_v_r_L_pred: torch.Tensor, log_v_r_V_pred: torch.Tensor,
                       v_r_target: torch.Tensor) -> torch.Tensor:
    """Trains the proxy's liquid head on dense (v_r < 1) synthetic states
    and its vapor head on dilute (v_r >= 1) states.

    CORRECTED (2026-07-08, see decisions.log) from the PI's proposed
    threshold v_r/b_mix < 3.0: verified empirically (via the already-
    implemented pr_b_i function) that Vc/b for Peng-Robinson is ~3.68
    (real methane Vc) to ~3.95 (PR's own predicted Zc=0.3074), not ~3.0 -
    off by 25-30%. Rather than add b_mix/P_c_mix plumbing to the dataset
    pipeline just to reproduce a threshold that's numerically wrong
    anyway, this uses v_r directly (already = v/v_c_mix in
    SyntheticPRDataset) compared to 1.0 (the critical volume itself) -
    simpler, no new dependencies, and not any less justified as a rough
    liquid/vapor heuristic classifier (this is already an approximation;
    real phase boundaries follow the T-dependent binodal, not a fixed
    v_r cutoff, regardless of which constant is used)."""
    is_liquid = v_r_target < 1.0
    log_v_r_gt = torch.log(v_r_target)
    sq_err_L = (log_v_r_L_pred - log_v_r_gt) ** 2
    sq_err_V = (log_v_r_V_pred - log_v_r_gt) ** 2
    loss = torch.where(is_liquid, sq_err_L, sq_err_V)
    return torch.mean(loss)


def masked_isofugacity_loss(ln_phi_L: torch.Tensor, ln_phi_V: torch.Tensor,
                             x: torch.Tensor, y: torch.Tensor, threshold: float = 1e-5,
                             huber_delta: float = 1.0) -> torch.Tensor:
    """Vectorized, singularity-free isofugacity loss using Huber (not raw
    squared) per-component residuals:
        sum_i huber(ln(phi_i^L) + ln(x_i) - ln(phi_i^V) - ln(y_i))
    masked to zero for components absent from the system (x_i or y_i
    below `threshold`), avoiding ln(0). Correctly avoids the torch.where
    gradient-leak pattern found in Stage 1 (see l_data docstring): the
    safe placeholder (1.0) is substituted into x_i/y_i BEFORE the log is
    ever taken, not after - so no NaN/-inf ever enters the graph, and
    multiplying the resulting FINITE per-element residual by a 0/1 mask is
    safe (0 * finite = 0, unlike 0 * NaN = NaN).

    CHANGED from raw squared error to Huber (2026-07-10, Milestone 5 first
    Stage 2 production run, see decisions.log): a few real experimental
    points get ln_phi predictions far from self-consistent (particularly
    at the vapor-branch conditions where Z can come out near the Z_safe
    floor - see unified_model.py's forward_properties docstring), giving
    residuals large enough that raw squared error let a handful of points
    dominate the batch-mean gradient every epoch (fixed 900-point dataset
    -> same offending points every epoch), destabilizing training the
    same way it did for the P_bubble term (see stage2_loss's P_bubble_loss
    docstring in train_stage2.py for the full diagnosis). Huber gives a
    bounded per-point gradient contribution beyond delta, so a few
    currently-bad predictions can't drown out the gradient signal from
    everything else."""
    total = 0.0
    for i in range(x.shape[1]):
        xi, yi = x[:, i:i + 1], y[:, i:i + 1]
        mask = ((xi > threshold) & (yi > threshold)).float()
        xi_safe = torch.where(xi > threshold, xi, torch.ones_like(xi))
        yi_safe = torch.where(yi > threshold, yi, torch.ones_like(yi))
        ln_f_L = ln_phi_L[:, i:i + 1] + torch.log(xi_safe)
        ln_f_V = ln_phi_V[:, i:i + 1] + torch.log(yi_safe)
        diff = ln_f_L - ln_f_V
        huber_elem = torch.nn.functional.huber_loss(diff, torch.zeros_like(diff),
                                                      delta=huber_delta, reduction="none")
        residual = huber_elem * mask
        total = total + torch.mean(residual)
    return total
