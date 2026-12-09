"""
Milestone 3b/5: Stage 2 (experimental fine-tuning) training loop.

For each experimental (T, P_exp, x, y) point:
  1. GNN + GSML produce h_1, h_2, k_12 (same as Stage 1).
  2. DirectVolumeProxy predicts initial v_r guesses for the liquid phase
     (composition x, T_r_L) and vapor phase (composition y, T_r_V) -
     NOTE T_r_L != T_r_V in general since Tc_mix depends on composition
     and x != y (see experimental_dataset.py).
  3. One Newton step (solve_volume_1step) corrects each toward P_exp.
  4. forward_properties at the corrected volumes gives ln_phi^L, ln_phi^V.
  5. Loss = bubble-pressure match (liquid branch, normalized by Pc_mix_x -
     a Kay's-rule estimate, adequate for loss scaling, not the EoS itself)
     + masked isofugacity residual (losses.masked_isofugacity_loss)
     + a background mechanical-stability regularizer (see below).

Both the proxy and the Newton corrector are used exactly as validated
previously - no new P/dP_dv_r formula introduced here.

MILESTONE 5 EXTENSIONS (2026-07-09, see decisions.log):

Anti-catastrophic-forgetting freezing scheme (PI directive, with one
correction accepted by the PI): the GNN molecular encoder is frozen
during Stage 2 (its embeddings were learned from 1.5M points and
shouldn't be corrupted by 900). GSML is deliberately left TRAINABLE,
diverging from the PI's literal spec (which only mentioned unfreezing
PINN_pure/PINN_mix) - flagged and confirmed with the PI before
implementing: Stage 1's synthetic ground truth was generated with
k_ij=0 throughout (Assumption #7), so GSML converges toward predicting
~0 for every pair; freezing it in Stage 2 would permanently pin k_ij at
that synthetic default and remove the model's only mechanism for
correcting mixture non-ideality from real binary VLE data - arguably
the main physical purpose of Stage 2. PINN_pure/PINN_mix remain
trainable as specified. The Direct Flash Proxy continues to be jointly
fine-tuned alongside the model (unchanged from the original design -
the PI's freeze directive did not mention the proxy either way).

Background stability regularizer: rather than generate a fresh 10,000-
point LHS grid (the PI's proposal), 10,000 single-phase points are
SUBSAMPLED from the already-validated, already-LHS-sampled 1.5M-point
synthetic dataset (03-computation/data/synthetic_pr.h5) - identical
statistical role (a fixed background grid the mechanical-stability
penalty is evaluated over during Stage 2, so deforming the potential
toward the sparse experimental points cannot introduce unphysical
positive dP/dv_r elsewhere), with no new data-generation code needed
since exactly this kind of point (single-phase-labeled, LHS-sampled)
already exists and was validated in Milestone 1a.
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SyntheticPRDataset, collate_fn  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from flash_proxy import DirectVolumeProxy, solve_volume_1step, solve_volume_nstep_differentiable  # noqa: E402
from held_out_split import load_or_build_split  # noqa: E402
from losses import l_stability, masked_isofugacity_loss  # noqa: E402
from real_flash_solver import bubble_point_solve_learned_differentiable, bubble_point_solve_learned_tbptt  # noqa: E402
from train_stage1 import ModelBundle  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "models"

N_BACKGROUND_POINTS = 10_000


def build_background_loader(n_points: int, n_batches_per_epoch: int, seed: int) -> DataLoader:
    """10,000-point single-phase background grid for the mechanical-
    stability regularizer - see module docstring for why this is
    subsampled from the existing synthetic dataset rather than freshly
    LHS-sampled."""
    full = SyntheticPRDataset()
    rng = np.random.default_rng(seed)
    single_phase_idx = np.where(full.is_single_phase)[0]
    chosen = rng.choice(single_phase_idx, size=min(n_points, len(single_phase_idx)), replace=False)
    subset = torch.utils.data.Subset(full, chosen.tolist())
    batch_size = max(1, len(subset) // max(n_batches_per_epoch, 1))
    return DataLoader(subset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)


def background_stability_loss(model: ModelBundle, bg_batch: dict, device: str, w_stab: float = 1.0) -> torch.Tensor:
    T_r = bg_batch["T_r"].to(device)
    v_r = bg_batch["v_r"].to(device)
    z = bg_batch["z"].to(device)
    T_c_mix = bg_batch["T_c_mix"].to(device)
    v_c_mix = bg_batch["v_c_mix"].to(device)
    is_single_phase = bg_batch["is_single_phase"].to(device)
    g1, g2 = bg_batch["batch_g1"].to(device), bg_batch["batch_g2"].to(device)

    h_1 = model.gnn(g1.x, g1.edge_index, g1.edge_attr, g1.batch)
    h_2 = model.gnn(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
    k_12 = model.gsml(h_1, h_2)
    out = model.eos.forward_properties(T_r, v_r, z, h_1, h_2, k_12, T_c_mix, v_c_mix)
    return l_stability(out["dP_dv_r"], is_single_phase, T_c_mix, v_c_mix, w_stab)


def liquid_branch_density_loss(v_r_L1: torch.Tensor, v_r_threshold: float = 3.0,
                                w_branch: float = 1.0) -> torch.Tensor:
    """Soft penalty added 2026-07-17 after a direct investigation (see
    decisions.log) found that the K=5 ensemble's liquid-branch corrected
    volume v_r_L1 bifurcates into two qualitatively different density
    regimes across members for 99.8% of the 900 real experimental
    points, and that this bifurcation is already present in the Direct
    Flash Proxy's RAW initial guess v_r_L0 before any Newton correction
    (median max/min ratio 19.78 before, 15.30 after - the correction
    step is not the cause). This regularizer encodes a real, dataset-
    wide physical fact rather than a fitted assumption: in
    ExperimentalVLEDataset, `x` always denotes the LIQUID-phase
    composition by construction (see experimental_dataset.py), and every
    fluid in this project's roster is measured well below its mixture
    critical point, so the true liquid-branch molar volume is reliably
    in the dense regime. Penalizing v_r_L1 for exceeding a threshold is
    the same category of physically-motivated regularizer as the
    existing background_stability_loss (a known constraint enforced
    softly during fine-tuning), not a new assumption introduced to
    force a particular answer."""
    violation = torch.relu(v_r_L1 - v_r_threshold)
    return w_branch * torch.mean(violation ** 2)


def branch_separation_loss(v_r_L1: torch.Tensor, v_r_V1: torch.Tensor, min_log_sep: float = 1.0,
                            w_separation: float = 0.0) -> torch.Tensor:
    """Added 2026-10-17 (FPE round-1 review response, Step 2): penalizes
    the liquid and vapor branch volumes for being too close together in
    log-space - the trivial same-root collapse mechanism diagnosed during
    the review response (isofugacity_root_check.csv: ~65% of pure-fluid
    points had v_r_L/v_r_V differing by <1e-6 relative, letting
    isofugacity_loss below be satisfied trivially - K_i=1 regardless of
    composition - rather than by a genuine equilibrium; the same
    mechanism independently blocked a working bubble-point flash solver
    from finding a consistent answer across different starting pressures,
    see real_flash_solver.py / run_multistart_flash_on_heldout.py).

    Every point in ExperimentalVLEDataset is a real, measured two-phase
    coexistence point well below the mixture critical point (see
    liquid_branch_density_loss's docstring for the same dataset-wide
    fact), so the TRUE liquid and vapor molar volumes differ
    substantially - typically more than an order of magnitude at
    subcritical conditions. min_log_sep=1.0 natural-log units (~2.7x) is
    a deliberately conservative floor, far below real subcritical L/V
    density ratios, so this is not tuned to force a particular numeric
    answer - it only fights the clearly-unphysical trivial collapse,
    exactly the same "soft, physically-motivated regularizer" category as
    the existing liquid_branch_density_loss/vapor_branch_density_loss,
    not a new kind of assumption."""
    if w_separation == 0.0:
        return torch.zeros((), device=v_r_L1.device)
    log_gap = (torch.log(v_r_V1.clamp(min=1e-6)) - torch.log(v_r_L1.clamp(min=1e-6))).abs()
    violation = torch.relu(min_log_sep - log_gap)
    return w_separation * torch.mean(violation ** 2)


def vapor_branch_density_loss(v_r_V1: torch.Tensor, v_r_threshold: float = 3.0,
                               w_branch_vapor: float = 0.0) -> torch.Tensor:
    """Symmetric counterpart to liquid_branch_density_loss, added
    2026-07-21 after decomposing the ensemble's reported branch
    bifurcation (see decisions.log) into two qualitatively different
    phenomena that the single "bifurcation" number had been conflating:
    for the LIQUID branch, 99.4% of bifurcating points already agree on
    regime (all members correctly dense) and differ only in the exact
    magnitude - genuine epistemic diversity, not a defect; for the VAPOR
    branch, 88.2% of bifurcating points are genuine cross-member
    classification disagreement (some members land dense, others
    dilute). Re-reading train_stage2.py at that point found the actual
    asymmetry likely responsible: liquid_branch_density_loss has applied
    a physically-motivated regime penalty to every member since
    2026-07-17, but no analogous penalty has ever constrained the vapor
    branch to the dilute regime every real vapor-phase measurement in
    this roster implies (same "well below the mixture critical point"
    argument as the liquid case, applied to the vapor composition `y`
    instead of the liquid composition `x`). This is a single-model,
    within-member penalty - not a cross-member anchor - so it does not
    share the cross-member anchor_loss's failure mode (that loss forced
    members toward a shared CONTINUOUS reference value and regressed
    real accuracy 7.55%->88.1% median error by suppressing genuine
    diversity; this loss only pushes a member to the correct SIDE of the
    threshold, same as the already-validated liquid penalty, and leaves
    within-regime diversity untouched)."""
    violation = torch.relu(v_r_threshold - v_r_V1)
    return w_branch_vapor * torch.mean(violation ** 2)


def volume_ordering_loss(v_r_L: torch.Tensor, v_r_V: torch.Tensor, delta_v: float = 1.5,
                          w_order: float = 0.0) -> torch.Tensor:
    """Per-member, per-point, SELF-REFERENTIAL constraint: v_r_V must
    exceed v_r_L by at least delta_v, for the SAME member's own two
    branch predictions on the SAME point - unlike vapor_branch_density_loss
    (an absolute threshold against a fixed constant, agnostic to what that
    member's own liquid volume was), this ties the two branches together
    directly, which is a materially different mechanism: a member could
    satisfy vapor_branch_density_loss (v_r_V1 > 3.0) while still having
    v_r_V1 < v_r_L1 for the same point if its OWN liquid guess also
    happened to exceed 3.0 - this loss forbids that specific
    self-inconsistency directly, which the earlier threshold-only
    penalty could not.

    Added 2026-07-25 (see decisions.log) after a direct measurement on
    the production ensemble found 25.2% of member/point v_r_V1-v_r_L1
    evaluations were ALREADY NEGATIVE (a physically impossible ordering
    away from the critical point - vapor volume smaller than liquid
    volume) and the median gap across all member/point pairs was only
    1.46 reduced-volume units. This directly informed delta_v: an
    externally-proposed delta_v=1.5 sits almost exactly at that
    empirical median, meaning a hard penalty at that value would fight
    roughly half of all current predictions, not just the 25.2% that are
    genuinely, physically wrong - a substantially more aggressive
    intervention than "fix the broken ones" implies. delta_v is
    therefore swept empirically (see experiment script) rather than
    accepted at face value, starting from a small value that targets
    close-to-zero/negative gaps specifically."""
    violation = torch.relu(v_r_L - v_r_V + delta_v)
    return w_order * torch.mean(violation ** 2)


def branch_anchor_loss(v_r_pred: torch.Tensor, v_r_ref: torch.Tensor, w_anchor: float = 0.0) -> torch.Tensor:
    """Pulls a single ensemble member's branch volume toward a fixed
    REFERENCE value (the already-converged single model's own
    prediction on the same batch, detached - not trainable) rather than
    only constraining it to be below a threshold.

    ADDED (2026-07-18, see decisions.log) after a fully from-scratch K=5
    ensemble retrain (fixing the loss-spike bugs) was found to have WORSE
    cross-member branch agreement than the earlier continuation-based
    fix (liquid: 0% -> 79.2% bifurcated at ratio>2, median ratio 1.10 ->
    3.35; vapor: previously not directly fixed, now 99.9% bifurcated,
    median ratio 352). Diagnosis: liquid_branch_density_loss's threshold
    penalty only requires each member to land SOMEWHERE below the
    threshold - it does not require different members to agree on WHERE
    below that threshold, and a genuinely from-scratch ensemble (different
    bootstrap fluid subsets, different init) is diverse enough that members
    land at different points within the "acceptable" region. The earlier
    continuation fix likely worked partly because all 5 members started
    from an already price-converged, mutually similar Stage 2 basin, not
    because the threshold penalty itself forces agreement. Anchoring to a
    fixed external reference (not another trainable member - avoids
    circular/moving-target dynamics) directly targets the actual
    diagnosed problem (member-to-member disagreement in the exact value)
    rather than only the individual-member regime (liquid vs vapor)."""
    if w_anchor == 0.0:
        return torch.zeros((), device=v_r_pred.device)
    # Anchored in log-space, with Huber rather than raw MSE (2026-07-18,
    # after a first real test run showed the raw-v_r MSE anchor staying
    # persistently large (600-12,000) over 100 epochs instead of
    # converging): v_r spans several orders of magnitude between dense
    # liquid (~0.1-1) and dilute vapor (~10-1000+) states, so a handful of
    # large-v_r vapor points dominate a raw MSE the same way raw MSE
    # dominated the P_bubble term before ITS Huber fix (see stage2_loss's
    # P_bubble_loss comment) - the same outlier-domination mechanism,
    # recognized and fixed the same way rather than re-litigated.
    log_pred = torch.log(v_r_pred.clamp(min=1e-6))
    log_ref = torch.log(v_r_ref.detach().clamp(min=1e-6))
    return w_anchor * torch.nn.functional.huber_loss(log_pred, log_ref, delta=1.0)


def stage2_loss(model: ModelBundle, proxy: DirectVolumeProxy, batch: dict, bg_batch: dict, device: str,
                 w_P: float = 1.0, w_phi: float = 1.0, w_stab: float = 1.0,
                 w_branch: float = 1.0, v_r_threshold: float = 3.0,
                 w_branch_proxy: float = 0.0, w_anchor: float = 0.0,
                 w_branch_vapor: float = 0.0, w_branch_vapor_proxy: float = 0.0,
                 w_order: float = 0.0, delta_v: float = 1.5,
                 ref_model: ModelBundle | None = None,
                 ref_proxy: "DirectVolumeProxy | None" = None,
                 newton_steps_train: int = 1,
                 w_separation: float = 0.0, min_log_sep: float = 1.0,
                 w_flash: float = 0.0, flash_n_outer: int = 5, flash_n_newton: int = 3,
                 flash_start_log_range: float = 0.0, flash_warmup_outer: int = 0) -> tuple[torch.Tensor, dict]:
    T_r_L = batch["T_r_L"].to(device)
    T_r_V = batch["T_r_V"].to(device)
    T_c_mix_x = batch["T_c_mix_x"].to(device)
    T_c_mix_y = batch["T_c_mix_y"].to(device)
    v_c_mix_x = batch["v_c_mix_x"].to(device)
    v_c_mix_y = batch["v_c_mix_y"].to(device)
    Pc_mix_x = batch["Pc_mix_x"].to(device)
    P_exp = batch["P_exp"].to(device)
    x = batch["x"].to(device)
    y = batch["y"].to(device)
    batch_g1 = batch["batch_g1"].to(device)
    batch_g2 = batch["batch_g2"].to(device)

    h_1 = model.gnn(batch_g1.x, batch_g1.edge_index, batch_g1.edge_attr, batch_g1.batch)
    h_2 = model.gnn(batch_g2.x, batch_g2.edge_index, batch_g2.edge_attr, batch_g2.batch)
    k_12 = model.gsml(h_1, h_2)

    log_P_exp = torch.log(P_exp.clamp(min=1.0))
    v_r_L0, _ = proxy(T_r_L, log_P_exp, x, h_1, h_2)
    _, v_r_V0 = proxy(T_r_V, log_P_exp, y, h_1, h_2)

    # newton_steps_train (2026-07-27, peer_review_report.md point 2.9): default
    # 1 reproduces the original train/eval mismatch exactly; passing the same
    # K used at evaluation (10) trains the potential against the same
    # near-equilibrium volume it is actually scored at - see
    # solve_volume_nstep_differentiable's docstring.
    v_r_L1 = solve_volume_nstep_differentiable(model.eos, T_r_L, P_exp, x, h_1, h_2, k_12,
                                                T_c_mix_x, v_c_mix_x, v_r_L0, n_steps=newton_steps_train)
    v_r_V1 = solve_volume_nstep_differentiable(model.eos, T_r_V, P_exp, y, h_1, h_2, k_12,
                                                T_c_mix_y, v_c_mix_y, v_r_V0, n_steps=newton_steps_train)

    out_L = model.eos.forward_properties(T_r_L, v_r_L1, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x)
    out_V = model.eos.forward_properties(T_r_V, v_r_V1, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y)

    # genuine flash-consistency loss (2026-10-17, FPE round-1 review
    # response, Step 3): everything above only ever evaluates the model
    # AT THE EXPERIMENTAL PRESSURE (a privately-given volume) - Step 2's
    # branch-separation regularizer fixed the trivial-root collapse this
    # causes but, tested at full ensemble scale, made real accuracy worse
    # (see decisions.log), because nothing taught the model WHERE the
    # correct separated equilibrium is. This runs the actual (bounded,
    # differentiable) bubble-point SEARCH and penalizes its own found
    # (P, y) against the real experimental values - training the model
    # against the same process it is evaluated with, not a proxy for it.
    if w_flash > 0.0:
        T_abs = T_r_L * T_c_mix_x  # reconstructs absolute T exactly (T_r_L := T/T_c_mix_x)
        Tc1, Tc2 = batch["Tc"][:, 0:1].to(device), batch["Tc"][:, 1:2].to(device)
        Vc1, Vc2 = batch["Vc"][:, 0:1].to(device), batch["Vc"][:, 1:2].to(device)
        is_pure_t = x[:, 0:1] > 0.9999
        # RANDOMIZED starting pressure (2026-10-18): every flash-loss run
        # so far trained with P_init FIXED at P_exp every step, which only
        # ever teaches the model to refine an already-good guess - it is
        # never asked to recover from a bad one, which is exactly the
        # failure mode the eval-time multi-start check exposed (median
        # 61-62% disagreement between a warm and a cold start). Sampling
        # P_init log-uniformly around P_exp (factor 10^u, u~Uniform(-r,r))
        # each step directly trains the property we actually want -
        # convergence regardless of starting point - instead of hoping a
        # model only ever shown a warm start happens to generalize to a
        # cold one. flash_start_log_range=0.0 (default) reproduces the
        # original fixed-P_exp behavior exactly, so this is strictly
        # opt-in and does not change any previously-reported run.
        if flash_start_log_range > 0.0:
            log_offset = (torch.rand_like(P_exp) * 2.0 - 1.0) * flash_start_log_range
            P_init = P_exp * torch.pow(10.0, log_offset)
        else:
            P_init = P_exp
        # TRUNCATED-BPTT (2026-10-18, Step 4): flash_n_outer above (5) is far
        # short of the n_outer=60 evaluation uses, a train/eval depth
        # mismatch that plausibly explains why Step 3 improved cross-start
        # self-consistency without improving accuracy. flash_warmup_outer>0
        # runs that many EXTRA outer iterations first under torch.no_grad()
        # (same cost profile as the eval-time loop - no graph retained, so
        # this is affordable at near-eval depth), then hands the
        # (detached) result to the same bounded differentiable tail as
        # before. flash_warmup_outer=0 (default) reproduces Step 3 exactly.
        if flash_warmup_outer > 0:
            flash_result = bubble_point_solve_learned_tbptt(
                model.eos, proxy, T_abs, x, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2, is_pure_t,
                P_init=P_init, y_init=y, n_outer_warmup=flash_warmup_outer,
                n_grad_outer=flash_n_outer, n_newton_steps=flash_n_newton,
            )
        else:
            flash_result = bubble_point_solve_learned_differentiable(
                model.eos, proxy, T_abs, x, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2, is_pure_t,
                P_init=P_init, y_init=y, n_outer=flash_n_outer, n_newton_steps=flash_n_newton,
            )
        flash_P_residual = (flash_result["P"] - P_exp) / Pc_mix_x
        flash_P_loss = torch.nn.functional.huber_loss(flash_P_residual, torch.zeros_like(flash_P_residual), delta=1.0)
        flash_y_residual = flash_result["y"][:, 0:1] - y[:, 0:1]
        flash_y_loss = torch.nn.functional.huber_loss(flash_y_residual, torch.zeros_like(flash_y_residual), delta=1.0)
        flash_loss = w_flash * (flash_P_loss + flash_y_loss)
    else:
        flash_loss = torch.zeros((), device=device)

    # P_bubble_loss uses Huber (smooth L1), not raw MSE - FOUND (2026-07-10,
    # Milestone 5 first production run, see decisions.log): a handful of
    # real experimental points at very low P_exp (a few Pa - the low-T tail
    # of some fluid's saturation curve) get a Stage-1-pretrained P_hat that
    # is off by up to 7 orders of magnitude (up to ~4e7 Pa vs P_exp ~2 Pa).
    # With raw MSE, that single point's squared residual (~300, vs ~O(1)
    # for well-predicted points) dominated the batch-mean gradient EVERY
    # epoch (same fixed 900-point dataset -> same offending points recur
    # identically each epoch) - global gradient-norm clipping (max_norm=1.0)
    # bounds the overall step size but not its DIRECTION, so training
    # oscillated violently (val_P_bubble swinging between ~7 and ~10,700
    # across epochs) without ever beating the epoch-2 checkpoint in 22
    # epochs of real production training. Huber loss gives a bounded
    # per-point gradient contribution (linear, not quadratic, beyond
    # delta=1.0 in these Pc_mix_x-normalized units) so a handful of
    # currently-very-wrong points can no longer drown out the gradient
    # signal from the other ~100+ well-behaved points in each batch - this
    # is the standard, well-established fix for exactly this failure mode
    # (SGD destabilized by a few large-residual outliers), not a
    # case-specific hack.
    # NOTE (2026-07-18, see decisions.log and losses.py's module docstring):
    # a pre-Huber clamp on P_residual was tried and reverted for the same
    # reason as Stage 1's a_res/Z/ln_phi clamp - it would zero the gradient
    # for any point whose residual exceeds the clamp, permanently
    # disabling correction for exactly the worst points rather than just
    # bounding a rare batch's contribution. Huber's own bounded-gradient
    # behavior (already in place) is the real safeguard; any remaining
    # epoch-level train_loss spikiness is handled by reporting the
    # per-epoch MEDIAN batch loss (train_stage2_epoch), not by touching
    # the loss fed to backward().
    P_residual = (out_L["P"] - P_exp) / Pc_mix_x
    P_bubble_loss = torch.nn.functional.huber_loss(P_residual, torch.zeros_like(P_residual), delta=1.0)
    isofugacity_loss = masked_isofugacity_loss(out_L["ln_phi"], out_V["ln_phi"], x, y)
    stability_loss = background_stability_loss(model, bg_batch, device, w_stab=1.0)
    branch_loss = liquid_branch_density_loss(v_r_L1, v_r_threshold=v_r_threshold, w_branch=w_branch)
    separation_loss = branch_separation_loss(v_r_L1, v_r_V1, min_log_sep=min_log_sep, w_separation=w_separation)
    # Applied directly to the RAW proxy guess v_r_L0, not only the
    # post-Newton v_r_L1 - the 2026-07-17 investigation found the
    # bifurcation already present at v_r_L0 (median ratio 19.78) and
    # barely changed by one Newton step (15.30 after), so a penalty on
    # v_r_L1 alone must propagate its gradient back through the Newton
    # step to reach the proxy; penalizing v_r_L0 directly is a more
    # direct correction of the actual source.
    branch_proxy_loss = liquid_branch_density_loss(v_r_L0, v_r_threshold=v_r_threshold, w_branch=w_branch_proxy)

    # Vapor-branch counterpart (2026-07-21, see vapor_branch_density_loss
    # docstring): symmetric single-model regime penalty, applied to both
    # the Newton-corrected v_r_V1 and the raw proxy guess v_r_V0, same
    # w_branch/w_branch_proxy split rationale as the liquid case.
    branch_vapor_loss = vapor_branch_density_loss(v_r_V1, v_r_threshold=v_r_threshold, w_branch_vapor=w_branch_vapor)
    branch_vapor_proxy_loss = vapor_branch_density_loss(v_r_V0, v_r_threshold=v_r_threshold,
                                                         w_branch_vapor=w_branch_vapor_proxy)

    # Volume-ordering constraint (2026-07-25, see volume_ordering_loss
    # docstring): self-referential v_r_V > v_r_L + delta_v, applied to
    # both the raw proxy guesses and the Newton-corrected values.
    order_loss = (volume_ordering_loss(v_r_L0, v_r_V0, delta_v=delta_v, w_order=w_order)
                  + volume_ordering_loss(v_r_L1, v_r_V1, delta_v=delta_v, w_order=w_order))

    # Cross-member anchor (2026-07-18, see branch_anchor_loss docstring):
    # pulls this member's liquid AND vapor branch volumes (both the raw
    # proxy guess and the Newton-corrected value) toward the reference
    # model's own prediction on the SAME batch, computed under no_grad
    # since the reference is a fixed target, not being trained here.
    anchor_loss = torch.zeros((), device=device)
    if w_anchor > 0.0 and ref_model is not None and ref_proxy is not None:
        # NOT wrapped in torch.no_grad() - compute_pressure_and_derivative
        # (called inside solve_volume_1step) needs autograd active
        # internally regardless of caller context (see flash_proxy.py's
        # module docstring); .detach() on the final outputs below achieves
        # the same "fixed target, no gradient into the reference model"
        # effect without disabling the Newton step's own internal autograd.
        rh_1 = ref_model.gnn(batch_g1.x, batch_g1.edge_index, batch_g1.edge_attr, batch_g1.batch)
        rh_2 = ref_model.gnn(batch_g2.x, batch_g2.edge_index, batch_g2.edge_attr, batch_g2.batch)
        rk_12 = ref_model.gsml(rh_1, rh_2)
        ref_v_r_L0, _ = ref_proxy(T_r_L, log_P_exp, x, rh_1, rh_2)
        _, ref_v_r_V0 = ref_proxy(T_r_V, log_P_exp, y, rh_1, rh_2)
        ref_v_r_L1 = solve_volume_1step(ref_model.eos, T_r_L, P_exp, x, rh_1, rh_2, rk_12,
                                         T_c_mix_x, v_c_mix_x, ref_v_r_L0).detach()
        ref_v_r_V1 = solve_volume_1step(ref_model.eos, T_r_V, P_exp, y, rh_1, rh_2, rk_12,
                                         T_c_mix_y, v_c_mix_y, ref_v_r_V0).detach()
        ref_v_r_L0 = ref_v_r_L0.detach()
        ref_v_r_V0 = ref_v_r_V0.detach()
        anchor_loss = (branch_anchor_loss(v_r_L0, ref_v_r_L0, w_anchor)
                       + branch_anchor_loss(v_r_V0, ref_v_r_V0, w_anchor)
                       + branch_anchor_loss(v_r_L1, ref_v_r_L1, w_anchor)
                       + branch_anchor_loss(v_r_V1, ref_v_r_V1, w_anchor))

    total = (w_P * P_bubble_loss + w_phi * isofugacity_loss + w_stab * stability_loss
             + branch_loss + branch_proxy_loss + branch_vapor_loss + branch_vapor_proxy_loss
             + order_loss + anchor_loss + separation_loss + flash_loss)
    breakdown = {"P_bubble": P_bubble_loss.item(), "isofugacity": isofugacity_loss.item(),
                 "stability": stability_loss.item(), "branch": branch_loss.item(),
                 "branch_proxy": branch_proxy_loss.item(),
                 "branch_vapor": branch_vapor_loss.item(), "branch_vapor_proxy": branch_vapor_proxy_loss.item(),
                 "order": order_loss.item(), "anchor": anchor_loss.item(),
                 "separation": separation_loss.item(), "flash": flash_loss.item(), "total": total.item()}
    return total, breakdown


def train_stage2_epoch(model, proxy, dataloader, bg_loader, trainable_params, optimizer, device,
                        w_P: float = 1.0, w_branch: float = 1.0, v_r_threshold: float = 3.0,
                        w_branch_proxy: float = 0.0, w_anchor: float = 0.0,
                        w_branch_vapor: float = 0.0, w_branch_vapor_proxy: float = 0.0,
                        w_order: float = 0.0, delta_v: float = 1.5,
                        ref_model=None, ref_proxy=None, newton_steps_train: int = 1,
                        w_separation: float = 0.0, min_log_sep: float = 1.0,
                        w_flash: float = 0.0, flash_n_outer: int = 5, flash_n_newton: int = 3,
                        flash_start_log_range: float = 0.0, flash_warmup_outer: int = 0) -> dict:
    """Returns the per-epoch MEDIAN of each batch's loss breakdown, not
    the mean - same rationale and same 2026-07-18 fix as
    train_stage1.py's train_stage1_epoch (see losses.py's module
    docstring): the known low-P catastrophic-tail points can still make
    a single batch's P_bubble_loss very large even with Huber's bounded
    gradient, and a mean over batches lets that one batch dominate the
    epoch's reported/plotted number. loss.backward() below is completely
    unaffected - the optimizer still sees the real per-batch loss."""
    model.train()
    per_batch = {"P_bubble": [], "isofugacity": [], "stability": [], "branch": [],
                 "branch_proxy": [], "branch_vapor": [], "branch_vapor_proxy": [], "order": [],
                 "anchor": [], "separation": [], "flash": [], "total": []}
    bg_iter = itertools.cycle(bg_loader)
    for batch in dataloader:
        bg_batch = next(bg_iter)
        optimizer.zero_grad()
        loss, breakdown = stage2_loss(model, proxy, batch, bg_batch, device, w_P=w_P, w_branch=w_branch,
                                       v_r_threshold=v_r_threshold, w_branch_proxy=w_branch_proxy,
                                       w_branch_vapor=w_branch_vapor, w_branch_vapor_proxy=w_branch_vapor_proxy,
                                       w_order=w_order, delta_v=delta_v,
                                       w_anchor=w_anchor, ref_model=ref_model, ref_proxy=ref_proxy,
                                       newton_steps_train=newton_steps_train,
                                       w_separation=w_separation, min_log_sep=min_log_sep,
                                       w_flash=w_flash, flash_n_outer=flash_n_outer, flash_n_newton=flash_n_newton,
                                       flash_start_log_range=flash_start_log_range, flash_warmup_outer=flash_warmup_outer)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        for k in per_batch:
            per_batch[k].append(breakdown[k])
    return {k: float(torch.tensor(v).median()) for k, v in per_batch.items()}


def evaluate_stage2(model, proxy, dataloader, bg_loader, device,
                     w_P: float = 1.0, w_branch: float = 1.0, v_r_threshold: float = 3.0,
                     w_branch_proxy: float = 0.0, w_anchor: float = 0.0,
                     w_branch_vapor: float = 0.0, w_branch_vapor_proxy: float = 0.0,
                     w_order: float = 0.0, delta_v: float = 1.5,
                     ref_model=None, ref_proxy=None, newton_steps_train: int = 1,
                     w_separation: float = 0.0, min_log_sep: float = 1.0,
                     w_flash: float = 0.0, flash_n_outer: int = 5, flash_n_newton: int = 3,
                        flash_start_log_range: float = 0.0, flash_warmup_outer: int = 0) -> dict:
    model.eval()
    totals = {"P_bubble": 0.0, "isofugacity": 0.0, "stability": 0.0, "branch": 0.0,
              "branch_proxy": 0.0, "branch_vapor": 0.0, "branch_vapor_proxy": 0.0,
              "order": 0.0, "anchor": 0.0, "separation": 0.0, "flash": 0.0, "total": 0.0}
    n_batches = 0
    bg_iter = itertools.cycle(bg_loader)
    for batch in dataloader:
        bg_batch = next(bg_iter)
        _, breakdown = stage2_loss(model, proxy, batch, bg_batch, device, w_P=w_P, w_branch=w_branch,
                                    v_r_threshold=v_r_threshold, w_branch_proxy=w_branch_proxy,
                                    w_branch_vapor=w_branch_vapor, w_branch_vapor_proxy=w_branch_vapor_proxy,
                                    w_order=w_order, delta_v=delta_v,
                                    w_anchor=w_anchor, ref_model=ref_model, ref_proxy=ref_proxy,
                                    newton_steps_train=newton_steps_train,
                                    w_separation=w_separation, min_log_sep=min_log_sep,
                                    w_flash=w_flash, flash_n_outer=flash_n_outer, flash_n_newton=flash_n_newton,
                                       flash_start_log_range=flash_start_log_range, flash_warmup_outer=flash_warmup_outer)
        for k in totals:
            totals[k] += breakdown[k]
        n_batches += 1
    return {k: v / n_batches for k, v in totals.items()}


def main(smoke_test: bool = False) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3 if smoke_test else 100)
    parser.add_argument("--batch-size", type=int, default=32 if smoke_test else 128)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--init-checkpoint", type=str, default=str(MODELS_DIR / "stage1_pretrain_best.pt"))
    parser.add_argument("--proxy-checkpoint", type=str, default=str(MODELS_DIR / "proxy_best.pt"))
    parser.add_argument("--checkpoint", type=str, default=str(MODELS_DIR / "stage2_finetune_best.pt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--w-P", type=float, default=1.0, dest="w_P")
    parser.add_argument("--w-branch", type=float, default=1.0, dest="w_branch")
    parser.add_argument("--w-branch-proxy", type=float, default=0.0, dest="w_branch_proxy")
    parser.add_argument("--v-r-threshold", type=float, default=3.0, dest="v_r_threshold")
    parser.add_argument("--select-by", type=str, default="isofugacity",
                         choices=["isofugacity", "P_bubble", "total"])
    parser.add_argument("--w-anchor", type=float, default=0.0, dest="w_anchor")
    parser.add_argument("--anchor-checkpoint", type=str, default=None, dest="anchor_checkpoint")
    parser.add_argument("--w-separation", type=float, default=0.0, dest="w_separation",
                         help="Weight on branch_separation_loss (FPE round-1 review response, Step 2): "
                              "penalizes the liquid/vapor branch volumes for collapsing onto the same "
                              "root, the mechanism behind both M2's trivial isofugacity residuals and "
                              "the multi-start bubble-point solver's failure to converge consistently.")
    parser.add_argument("--min-log-sep", type=float, default=1.0, dest="min_log_sep")
    parser.add_argument("--w-flash", type=float, default=0.0, dest="w_flash",
                         help="Weight on the genuine differentiable bubble-point flash-consistency "
                              "loss (FPE round-1 review response, Step 3): trains the model against "
                              "the actual (bounded) equilibrium SEARCH it is evaluated with, instead "
                              "of only ever being scored at a privately-given volume. 0.0 (default) "
                              "disables it and reproduces prior behavior exactly.")
    parser.add_argument("--flash-n-outer", type=int, default=5, dest="flash_n_outer")
    parser.add_argument("--flash-n-newton", type=int, default=3, dest="flash_n_newton")
    parser.add_argument("--flash-start-log-range", type=float, default=0.0, dest="flash_start_log_range",
                         help="If > 0, the flash loss's starting pressure is sampled log-uniformly "
                              "within +/- this many orders of magnitude of P_exp each step, instead "
                              "of always starting exactly at P_exp - trains robustness to starting "
                              "point directly. 0.0 (default) reproduces the fixed-P_exp behavior.")
    parser.add_argument("--flash-warmup-outer", type=int, default=0, dest="flash_warmup_outer",
                         help="Truncated-BPTT (Step 4): if > 0, runs this many EXTRA outer "
                              "bubble-point iterations under torch.no_grad() before the "
                              "flash_n_outer differentiable tail, so the differentiable part starts "
                              "from a point much closer to actual (eval-depth) convergence instead "
                              "of from P_exp directly. 0 (default) reproduces Step 3 exactly.")
    parser.add_argument("--w-branch-vapor", type=float, default=0.0, dest="w_branch_vapor")
    parser.add_argument("--w-branch-vapor-proxy", type=float, default=0.0, dest="w_branch_vapor_proxy")
    parser.add_argument("--w-order", type=float, default=0.0, dest="w_order")
    parser.add_argument("--delta-v", type=float, default=1.5, dest="delta_v")
    parser.add_argument("--newton-steps-train", type=int, default=1, dest="newton_steps_train",
                         help="Number of Newton correction steps used DURING training (default 1, the "
                              "original design). Passing 10 matches the fixed K=10 used at evaluation "
                              "(peer_review_report.md point 2.9).")
    parser.add_argument("--smoke-test", action="store_true")
    args, _ = parser.parse_known_args()
    smoke_test = smoke_test or args.smoke_test

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train_stage2] device={device}", file=sys.stderr)

    dataset = ExperimentalVLEDataset()
    print(f"[train_stage2] Loaded {len(dataset)} experimental points "
          f"({dataset.is_pure.sum()} pure + {(~dataset.is_pure).sum()} binary)", file=sys.stderr)

    # DATA-LEAKAGE FIX (2026-07-27, see held_out_split.py and decisions.log):
    # a fixed 179-point test split (held_out_split.py, stratified per fluid)
    # is excluded here BEFORE the train/val split below, and is never seen
    # by this script in any form - not a gradient update, not the internal
    # val_loader used for checkpoint selection. Every evaluation script
    # (benchmark_pareto.py, make_diagnostic_figures.py, etc.) now scores
    # exclusively on that same held-out set, so no reported accuracy number
    # can be measured on a point this training loop has touched.
    split = load_or_build_split()
    train_val_pool = torch.utils.data.Subset(dataset, split["train_val_idx"])
    print(f"[train_stage2] held-out test split: {split['n_test']} points excluded from ALL Stage 2 "
          f"training/validation ({split['n_train_val']} remain for train+val)", file=sys.stderr)

    n_val = max(int(0.1 * len(train_val_pool)), 1)
    n_train = len(train_val_pool) - n_val
    train_set, val_set = random_split(train_val_pool, [n_train, n_val],
                                       generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_experimental)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_experimental)

    n_train_batches = max(1, (len(train_set) + args.batch_size - 1) // args.batch_size)
    n_val_batches = max(1, (len(val_set) + args.batch_size - 1) // args.batch_size)
    train_bg_loader = build_background_loader(N_BACKGROUND_POINTS, n_train_batches, seed=args.seed)
    val_bg_loader = build_background_loader(max(1, N_BACKGROUND_POINTS // 5), n_val_batches, seed=args.seed + 1)
    print(f"[train_stage2] background stability grid: {N_BACKGROUND_POINTS} points "
          f"(train) sampled from the existing single-phase-labeled synthetic dataset", file=sys.stderr)

    model = ModelBundle().to(device)
    init_ckpt_path = Path(args.init_checkpoint)
    if init_ckpt_path.exists():
        ckpt = torch.load(init_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"[train_stage2] loaded Stage 1 weights from {init_ckpt_path} "
              f"(stage1 val_loss={ckpt.get('val_loss', 'unknown')})", file=sys.stderr)
    else:
        print(f"[train_stage2] WARNING: {init_ckpt_path} not found - fine-tuning from UNTRAINED weights. "
              f"Run train_stage1.py first for a real Stage 2 run.", file=sys.stderr)

    # Freeze the GNN molecular encoder only - GSML, PINN_pure, PINN_mix stay
    # trainable (see module docstring for the GSML-unfreeze rationale, PI-confirmed).
    for p in model.gnn.parameters():
        p.requires_grad_(False)

    proxy = DirectVolumeProxy().to(device)
    proxy_ckpt_path = Path(args.proxy_checkpoint)
    if proxy_ckpt_path.exists():
        pckpt = torch.load(proxy_ckpt_path, map_location=device)
        proxy.load_state_dict(pckpt["proxy"])
        print(f"[train_stage2] loaded proxy weights from {proxy_ckpt_path} "
              f"(proxy val_loss={pckpt.get('val_loss', 'unknown')})", file=sys.stderr)
    else:
        print(f"[train_stage2] WARNING: {proxy_ckpt_path} not found - using UNTRAINED proxy weights.",
              file=sys.stderr)

    trainable_params = [p for p in model.parameters() if p.requires_grad] + list(proxy.parameters())
    n_frozen = sum(p.numel() for p in model.gnn.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[train_stage2] {n_frozen:,} GNN params frozen, {n_trainable:,} params trainable "
          f"(GSML + PINN_pure + PINN_mix + proxy)", file=sys.stderr)

    ref_model, ref_proxy = None, None
    if args.anchor_checkpoint is not None:
        ref_model = ModelBundle().to(device).eval()
        ref_proxy = DirectVolumeProxy().to(device).eval()
        anchor_ckpt = torch.load(args.anchor_checkpoint, map_location=device)
        ref_model.load_state_dict(anchor_ckpt["model"])
        ref_proxy.load_state_dict(anchor_ckpt["proxy"])
        for p in ref_model.parameters():
            p.requires_grad_(False)
        for p in ref_proxy.parameters():
            p.requires_grad_(False)
        print(f"[train_stage2] loaded branch-anchor reference from {args.anchor_checkpoint} "
              f"(w_anchor={args.w_anchor})", file=sys.stderr)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    best_val_isofugacity = float("inf")
    t_start = time.time()
    for epoch in range(args.epochs):
        t0 = time.time()
        train_metrics = train_stage2_epoch(model, proxy, train_loader, train_bg_loader,
                                            trainable_params, optimizer, device,
                                            w_P=args.w_P, w_branch=args.w_branch,
                                            v_r_threshold=args.v_r_threshold, w_branch_proxy=args.w_branch_proxy,
                                            w_branch_vapor=args.w_branch_vapor,
                                            w_branch_vapor_proxy=args.w_branch_vapor_proxy,
                                            w_order=args.w_order, delta_v=args.delta_v,
                                            w_anchor=args.w_anchor, ref_model=ref_model, ref_proxy=ref_proxy,
                                            newton_steps_train=args.newton_steps_train,
                                            w_separation=args.w_separation, min_log_sep=args.min_log_sep,
                                            w_flash=args.w_flash, flash_n_outer=args.flash_n_outer,
                                            flash_n_newton=args.flash_n_newton,
                                            flash_start_log_range=args.flash_start_log_range,
                                            flash_warmup_outer=args.flash_warmup_outer)
        val_metrics = evaluate_stage2(model, proxy, val_loader, val_bg_loader, device,
                                       w_P=args.w_P, w_branch=args.w_branch,
                                       v_r_threshold=args.v_r_threshold, w_branch_proxy=args.w_branch_proxy,
                                       w_branch_vapor=args.w_branch_vapor,
                                       w_branch_vapor_proxy=args.w_branch_vapor_proxy,
                                       w_order=args.w_order, delta_v=args.delta_v,
                                       w_anchor=args.w_anchor, ref_model=ref_model, ref_proxy=ref_proxy,
                                       newton_steps_train=args.newton_steps_train,
                                       w_separation=args.w_separation, min_log_sep=args.min_log_sep,
                                       w_flash=args.w_flash, flash_n_outer=args.flash_n_outer,
                                       flash_n_newton=args.flash_n_newton,
                                       flash_start_log_range=args.flash_start_log_range,
                                       flash_warmup_outer=args.flash_warmup_outer)
        print(f"[train_stage2] epoch {epoch+1}/{args.epochs} "
              f"train_loss={train_metrics['total']:.6e} val_loss={val_metrics['total']:.6e} "
              f"val_P_bubble={val_metrics['P_bubble']:.6e} val_isofugacity={val_metrics['isofugacity']:.6e} "
              f"val_branch={val_metrics['branch']:.6e} val_branch_proxy={val_metrics['branch_proxy']:.6e} "
              f"val_branch_vapor={val_metrics['branch_vapor']:.6e} "
              f"val_branch_vapor_proxy={val_metrics['branch_vapor_proxy']:.6e} "
              f"val_order={val_metrics['order']:.6e} "
              f"val_anchor={val_metrics['anchor']:.6e} "
              f"val_separation={val_metrics['separation']:.6e} "
              f"val_flash={val_metrics['flash']:.6e} "
              f"val_stability={val_metrics['stability']:.6e} ({time.time()-t0:.1f}s)", file=sys.stderr)

        select_metric = val_metrics[args.select_by]
        if checkpoint_path is not None and select_metric < best_val_isofugacity:
            best_val_isofugacity = select_metric
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "proxy": proxy.state_dict(),
                        "val_isofugacity": val_metrics["isofugacity"], "val_P_bubble": val_metrics["P_bubble"],
                        "epoch": epoch + 1}, checkpoint_path)
            print(f"[train_stage2] new best val_{args.select_by}={best_val_isofugacity:.6e} -> saved {checkpoint_path}",
                  file=sys.stderr)
    print(f"[train_stage2] TOTAL TIME {time.time()-t_start:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    smoke = "--smoke-test" in sys.argv
    raise SystemExit(main(smoke_test=smoke))
