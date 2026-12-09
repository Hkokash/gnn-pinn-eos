"""
Review response (FPE round 1, Reviewer #2 M1 / Reviewer #1's matching major
comment): a genuine bubble-point flash solver - given T and LIQUID
composition x, solves for the UNKNOWN pressure P and vapor composition y,
using the model's own fugacity coefficients. P_exp is used only AFTERWARD
to score accuracy, never as an input to the solve itself. This is the
structural fix for both M1 (the old "predicted pressure" was the residual
of a Newton solve that took P_exp as its target) and, as a side effect,
M2 (the old liquid/vapor volume solves were two independent Newton calls
privately handed the same target pressure, which is exactly what let them
collapse onto the same root for ~65% of pure-fluid points - see
isofugacity_root_check.csv / the FPE round 1 verification pass).

ALGORITHM (standard successive-substitution bubble-point, e.g. Smith/
Van Ness/Abbott or Michelsen & Mollerup):
    given T, x; unknowns P, y
    repeat:
        solve v_r^L at (T, P, x)  -> ln(phi_i^L)
        solve v_r^V at (T, P, y)  -> ln(phi_i^V)
        K_i = exp(ln(phi_i^L) - ln(phi_i^V))
        y_i_new = K_i * x_i  ;  S = sum_i(y_i_new)  ;  y_new = y_new / S
        P_new = P * S   (S -> 1 at convergence)
    until |S - 1| < tol
For a pure fluid (x = y = [1, 0], dummy second slot zeroed by construction
elsewhere in this codebase), this reduces EXACTLY to the 1-D saturation-
pressure condition ln(phi_1^L) = ln(phi_1^V): S = K_1*1 + K_2*0 = K_1, and
y_new = [K_1, 0]/K_1 = [1, 0], i.e. the composition update is a no-op and
the multiplicative P update alone drives P to the saturation pressure. One
code path handles both pure and binary points, matching how the rest of
this project's evaluation pipeline already unifies them (experimental_dataset.py).

This module provides TWO interchangeable inner-solve backends behind the
same outer bubble_point_solve() loop, so the outer algorithm itself can be
validated against a trusted, independent, CLOSED-FORM reference
(validate_real_flash_solver.py) before being trusted on the learned model:
  - classical PR (analytic Cardano roots, pr_baseline.py - already
    cross-validated to 4.4e-7 against this project's own autograd ground
    truth, see pr_baseline.py docstring)
  - the trained GNN-PINN model (iterative Newton volume solve,
    flash_proxy.solve_volume_nstep)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flash_proxy import V_R_CLAMP_MAX, V_R_CLAMP_MIN, solve_volume_nstep, solve_volume_nstep_differentiable  # noqa: E402
from pr_baseline import pr_ln_phi, solve_cubic_volume_roots_classical  # noqa: E402


def lee_kesler_mix_torch(z1: torch.Tensor, Tc1: torch.Tensor, Tc2: torch.Tensor,
                          Vc1: torch.Tensor, Vc2: torch.Tensor, is_pure: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch port of dataset.py's _lee_kesler_mixture_batch (same formula,
    reused not reimplemented-from-scratch) - needed here because, unlike
    every other evaluation script in this project, the bubble-point solve
    updates y every outer iteration, so Tc_mix(y)/Vc_mix(y) must be
    recomputed at each step rather than read once from the fixed
    experimental y."""
    z2 = 1.0 - z1
    w11 = (2 * Vc1 ** (1 / 3)) ** 3
    w22 = (2 * Vc2 ** (1 / 3)) ** 3
    w12 = (Vc1 ** (1 / 3) + Vc2 ** (1 / 3)) ** 3
    Vc_mix = 0.125 * (z1 * z1 * w11 + z2 * z2 * w22 + 2 * z1 * z2 * w12)
    Tc_mix = (1.0 / (8.0 * Vc_mix)) * (
        z1 * z1 * w11 * Tc1 + z2 * z2 * w22 * Tc2 + 2 * z1 * z2 * w12 * torch.sqrt(Tc1 * Tc2)
    )
    Tc_mix = torch.where(is_pure, Tc1, Tc_mix)
    Vc_mix = torch.where(is_pure, Vc1, Vc_mix)
    return Tc_mix, Vc_mix


# ============================================================
# Backend 1: trained GNN-PINN model (iterative inner volume solve)
# ============================================================
def learned_ln_phi_at_P(model_eos, proxy, T: torch.Tensor, P: torch.Tensor, z: torch.Tensor,
                         h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                         Tc1: torch.Tensor, Tc2: torch.Tensor, Vc1: torch.Tensor, Vc2: torch.Tensor,
                         is_pure: torch.Tensor, branch: str, n_steps: int = 10) -> dict:
    """Given ABSOLUTE T, P (the CURRENT OUTER-LOOP TRIAL value - not a
    fixed target baked in from outside) and composition z, mixes Tc/Vc for
    THIS z, gets an initial v_r guess from the proxy, and runs the
    existing solve_volume_nstep machinery unmodified. The only thing that
    changes versus the old (circular) evaluation is that P here is a
    variable the outer loop updates, not P_exp."""
    Tc_mix, Vc_mix = lee_kesler_mix_torch(z[:, 0:1], Tc1, Tc2, Vc1, Vc2, is_pure)
    T_r = T / Tc_mix
    log_P = torch.log(P.clamp(min=1.0))
    v_r_0_L, v_r_0_V = proxy(T_r, log_P, z, h_1, h_2)
    v_r_0 = v_r_0_L if branch == "liquid" else v_r_0_V
    v_r = solve_volume_nstep(model_eos, T_r, P, z, h_1, h_2, k_12, Tc_mix, Vc_mix, v_r_0, n_steps=n_steps)
    out = model_eos.forward_properties(T_r, v_r, z, h_1, h_2, k_12, Tc_mix, Vc_mix)
    out["v_r"] = v_r
    return out


def learned_ln_phi_at_P_differentiable(model_eos, proxy, T: torch.Tensor, P: torch.Tensor, z: torch.Tensor,
                                        h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                                        Tc1: torch.Tensor, Tc2: torch.Tensor, Vc1: torch.Tensor, Vc2: torch.Tensor,
                                        is_pure: torch.Tensor, branch: str, n_steps: int = 3) -> dict:
    """TRAINING-time counterpart to learned_ln_phi_at_P: identical, except
    it calls solve_volume_nstep_differentiable (no detach, gradients flow
    all the way back to the model's parameters through every inner Newton
    step) instead of the detaching eval-only solve_volume_nstep. n_steps
    default lowered to 3 (vs. eval's 10) - training only needs a usable
    gradient signal, not eval-level precision, and keeping the inner chain
    short bounds the graph the OUTER differentiable loop around this will
    retain (see bubble_point_solve_learned_differentiable's docstring for
    why that bound matters)."""
    Tc_mix, Vc_mix = lee_kesler_mix_torch(z[:, 0:1], Tc1, Tc2, Vc1, Vc2, is_pure)
    T_r = T / Tc_mix
    log_P = torch.log(P.clamp(min=1.0))
    v_r_0_L, v_r_0_V = proxy(T_r, log_P, z, h_1, h_2)
    v_r_0 = v_r_0_L if branch == "liquid" else v_r_0_V
    v_r = solve_volume_nstep_differentiable(model_eos, T_r, P, z, h_1, h_2, k_12, Tc_mix, Vc_mix, v_r_0,
                                             n_steps=n_steps)
    out = model_eos.forward_properties(T_r, v_r, z, h_1, h_2, k_12, Tc_mix, Vc_mix)
    out["v_r"] = v_r
    return out


def bubble_point_solve_learned_differentiable(model_eos, proxy, T: torch.Tensor, x: torch.Tensor,
                                               h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                                               Tc1: torch.Tensor, Tc2: torch.Tensor, Vc1: torch.Tensor,
                                               Vc2: torch.Tensor, is_pure: torch.Tensor, P_init: torch.Tensor,
                                               y_init: torch.Tensor, n_outer: int = 5,
                                               n_newton_steps: int = 3) -> dict:
    """TRAINING-time counterpart to bubble_point_solve_learned (FPE round-1
    review response, Step 3 - 2026-10-17). Added because Step 2 (the
    branch-separation regularizer) genuinely fixed the trivial-root
    collapse but made real accuracy WORSE at full scale: it taught the
    model to keep the liquid/vapor branches apart without ever teaching it
    WHERE the correct, separated equilibrium actually is, since every
    existing Stage 2 loss term only ever evaluates the model AT THE
    EXPERIMENTAL PRESSURE (a privately-given volume), never through an
    actual search for an unknown P. This function closes that gap: it
    runs the SAME successive-substitution bubble-point algorithm as the
    (already independently validated) eval-time solver, but WITHOUT ANY
    DETACH - gradients flow from the final (P, y) all the way back through
    every outer iteration and every inner Newton step to the model's
    parameters, so a loss comparing the genuinely-searched-for P/y against
    the real experimental P_exp/y_exp directly teaches the potential
    surface to be correct under the actual search process it will be
    evaluated with - not just locally consistent at a privately-handed
    answer.

    DELIBERATELY BOUNDED (n_outer=5, n_newton_steps=3, both far below the
    eval-time defaults of 60/10): a fully undetached chain this deep
    already retains a graph roughly n_outer x n_newton_steps x (2 phases)
    computation units long per training point - the EXACT mechanism that
    caused the 12,000-CPU-second runaway process when the (eval-only,
    meant-to-detach) outer loop in bubble_point_solve_learned was first
    built without detaching between OUTER iterations. Keeping both counts
    small here is a deliberate, tested tradeoff (verified with a smoke
    test before any real training run) - enough iterations for a useful
    gradient, not so many that backprop becomes intractable. P_init/y_init
    are expected to be the EXPERIMENTAL P_exp/y_exp during training (a
    legitimate warm start for optimization - unlike evaluation, training
    is not trying to prove the search is unbiased, only to produce a
    useful gradient efficiently); this is categorically different from
    evaluation, which must never do this (see module docstring)."""
    P = P_init
    y = y_init
    for _ in range(n_outer):
        out_L = learned_ln_phi_at_P_differentiable(model_eos, proxy, T, P, x, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2,
                                                     is_pure, branch="liquid", n_steps=n_newton_steps)
        out_V = learned_ln_phi_at_P_differentiable(model_eos, proxy, T, P, y, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2,
                                                     is_pure, branch="vapor", n_steps=n_newton_steps)
        K = torch.exp((out_L["ln_phi"] - out_V["ln_phi"]).clamp(-30, 30))
        y_new_unnorm = K * x
        S = y_new_unnorm.sum(dim=1, keepdim=True)
        y = y_new_unnorm / S.clamp(min=1e-12)
        damp = 0.5
        S_damped = 1.0 + damp * (S - 1.0)
        P = torch.maximum(torch.minimum(P * S_damped, P * 3.0), torch.ones_like(P))
    # one final evaluation at the converged (P, y) so the returned ln_phi
    # is consistent with the returned P/y (the loop above ends on a P
    # update, so out_L/out_V from the last iteration were computed at the
    # PREVIOUS P)
    out_L = learned_ln_phi_at_P_differentiable(model_eos, proxy, T, P, x, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2,
                                                 is_pure, branch="liquid", n_steps=n_newton_steps)
    out_V = learned_ln_phi_at_P_differentiable(model_eos, proxy, T, P, y, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2,
                                                 is_pure, branch="vapor", n_steps=n_newton_steps)
    return {"P": P, "y": y, "ln_phi_L": out_L["ln_phi"], "ln_phi_V": out_V["ln_phi"],
            "v_r_L": out_L["v_r"], "v_r_V": out_V["v_r"]}


def bubble_point_solve_learned_tbptt(model_eos, proxy, T: torch.Tensor, x: torch.Tensor,
                                      h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                                      Tc1: torch.Tensor, Tc2: torch.Tensor, Vc1: torch.Tensor,
                                      Vc2: torch.Tensor, is_pure: torch.Tensor, P_init: torch.Tensor,
                                      y_init: torch.Tensor, n_outer_warmup: int = 25,
                                      n_grad_outer: int = 5, n_newton_steps: int = 3) -> dict:
    """Truncated-BPTT counterpart to bubble_point_solve_learned_differentiable
    (FPE round-1 review response, Step 4 - 2026-10-18). Motivation: Step 3's
    differentiable solve is bounded to n_outer=5 total outer iterations (see
    that function's docstring for why - graph size), while EVALUATION runs
    n_outer=60. The model was therefore trained to be correct after ~5
    successive-substitution iterations and evaluated after up to 60 - a
    train/eval depth mismatch that is itself a plausible explanation for why
    Step 3 improved cross-start self-consistency (which only requires the
    SAME shallow basin to be reachable from different starts) without
    improving absolute accuracy (which requires the basin reached after deep
    convergence to be the right one).

    This runs n_outer_warmup additional outer iterations FIRST, using the
    SAME detach-between-outer-iterations pattern bubble_point_solve_learned
    already uses at eval time (NOT torch.no_grad() - this model computes
    pressure via an internal torch.autograd.grad call on the residual
    Helmholtz potential, compute_pressure_and_derivative's own
    create_graph=True double-backward for dA/dv_r, which requires a live
    grad_fn on its input even for a single forward call; wrapping that in
    no_grad raised "element 0 of tensors does not require grad" immediately
    - caught in a smoke test before any real training run). Detaching P/y
    between outer iterations (identical to the eval loop, and the same fix
    that resolved the original 12,000-CPU-second runaway) keeps each
    iteration's graph bounded regardless of how many warmup iterations run,
    using the plain damped update (no escape-jump heuristic - this is a
    training-time warmup from a legitimate P_exp-informed start, not the
    zero-information search bubble_point_solve_learned must perform at eval
    time). After warmup, P and y are handed to EXACTLY the same no-detach
    differentiable tail as bubble_point_solve_learned_differentiable
    (n_grad_outer iterations), so gradients still only ever flow through a
    short, bounded chain - but that chain now starts from a point
    ~n_outer_warmup iterations closer to actual convergence, much closer to
    what evaluation will see, instead of from P_exp/y_exp directly."""
    P = P_init.clone()
    y = y_init.clone()
    for _ in range(n_outer_warmup):
        out_L = learned_ln_phi_at_P(model_eos, proxy, T, P, x, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2,
                                     is_pure, branch="liquid", n_steps=n_newton_steps)
        out_V = learned_ln_phi_at_P(model_eos, proxy, T, P, y, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2,
                                     is_pure, branch="vapor", n_steps=n_newton_steps)
        K = torch.exp((out_L["ln_phi"] - out_V["ln_phi"]).clamp(-30, 30))
        y_new_unnorm = K * x
        S = y_new_unnorm.sum(dim=1, keepdim=True)
        y = (y_new_unnorm / S.clamp(min=1e-12)).detach()
        damp = 0.5
        S_damped = 1.0 + damp * (S - 1.0)
        P = torch.maximum(torch.minimum(P * S_damped, P * 3.0), torch.ones_like(P)).detach()
    return bubble_point_solve_learned_differentiable(
        model_eos, proxy, T, x, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2, is_pure, P, y,
        n_outer=n_grad_outer, n_newton_steps=n_newton_steps,
    )


def bubble_point_solve_learned(model_eos, proxy, T: torch.Tensor, x: torch.Tensor,
                                h_1: torch.Tensor, h_2: torch.Tensor, k_12: torch.Tensor,
                                Tc1: torch.Tensor, Tc2: torch.Tensor, Vc1: torch.Tensor, Vc2: torch.Tensor,
                                is_pure: torch.Tensor, P_init: torch.Tensor, y_init: torch.Tensor,
                                n_outer: int = 60, tol: float = 1e-6, n_newton_steps: int = 10,
                                trivial_root_rel_tol: float = 0.01) -> dict:
    """Successive-substitution bubble-point solve against the trained
    GNN-PINN potential. P_init/y_init are ONLY starting guesses (standard
    practice for any flash algorithm, classical or learned) - the
    converged P is free to land anywhere; P_exp is never referenced inside
    this function, only by the caller afterward for scoring.

    BUG FOUND AND FIXED during the first real run against the ensemble
    (2026-10-16): P and y were never detached between OUTER iterations,
    only within solve_volume_nstep's own INNER Newton steps. Since
    compute_pressure_and_derivative builds a fresh create_graph=True
    autograd graph on every call (needed for its internal da/dv_r double-
    backward), and P/y from one outer iteration fed directly into the
    next without a break, the graph compounded across all 60 outer
    iterations - exactly the 8GB-at-large-batch-size failure mode
    flash_proxy.py's own docstring already describes for its inner loop,
    reproduced here one level up. Caught because the resulting process
    accumulated >12,000 CPU-seconds and unbounded memory within ~13
    minutes on a 201-point/batch-32 CPU run that should have taken
    seconds to a few minutes; killed before completion, root-caused, and
    fixed by detaching every outer-loop state tensor every iteration (this
    loop is eval-only and never backpropagated through end-to-end, so
    detaching is free and loses nothing - identical justification to
    solve_volume_nstep's own detach).

    TRIVIAL-ROOT GUARD ADDED (2026-10-16, after the multi-start robustness
    check found 0/201 points converging to an answer that agreed across
    starting pressures): the liquid and vapor volume solves can land on
    the SAME root at a trial P - the exact mechanism diagnosed for M2
    (isofugacity_root_check.csv, ~65% of pure-fluid points under the old
    fixed-P evaluation). In that state K_i = exp(ln_phi_L - ln_phi_V) = 1
    identically regardless of composition, so S = sum(K_i*x_i) = 1
    trivially - the solver reports "converged" immediately, wherever it
    happened to start, having learned nothing about the real equilibrium.
    This is NOT a full Michelsen tangent-plane-distance stability
    analysis (that is real future work, flagged as such rather than
    quietly built in under a simpler name) - it is a lighter-weight,
    disclosed heuristic: a point is only accepted as genuinely converged
    if the liquid/vapor volumes are MEANINGFULLY DISTINCT
    (trivial_root_rel_tol, default 1%) at the residual-minimizing
    iterate, and whenever a trial P lands in a same-root state, the
    update is switched from the (uninformative, since K=1 gives no
    gradient toward the true equilibrium) S-driven multiplicative update
    to an explicit exploratory escape jump, growing geometrically (3x per
    stuck iteration) in a FIXED direction per point - away from whichever
    pressure extreme it started near, toward a central pivot
    (1e4.5 Pa ~ the geometric middle of the 1e2-1e7 Pa multi-start grid) -
    rather than freezing there and calling it an answer. An earlier
    version alternated direction every iteration (2x up on even
    iterations, 2x down on odd); that just oscillates between two values
    forever instead of searching, so it never actually escaped anything -
    caught in the very first smoke test (stuck exactly at P_init with
    v_r_rel_diff=0.0 after 60 "iterations") before being trusted on the
    real multi-start run."""
    P = P_init.clone()
    y = y_init.clone()
    P_best, S_best = P.clone(), torch.full_like(P, float("inf"))
    v_r_L_best = torch.zeros_like(P)
    v_r_V_best = torch.zeros_like(P)
    converged = torch.zeros_like(P, dtype=torch.bool)
    # fixed per-point escape direction, decided ONCE from the starting
    # guess (not re-evaluated every iteration, so the search is monotonic
    # rather than flip-flopping): +1 (grow) if P_init is below the pivot,
    # -1 (shrink) if above
    pivot = torch.full_like(P, 10 ** 4.5)
    escape_direction = torch.sign(pivot - P_init)
    escape_direction = torch.where(escape_direction == 0, torch.ones_like(escape_direction), escape_direction)

    for it in range(n_outer):
        out_L = learned_ln_phi_at_P(model_eos, proxy, T, P, x, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2, is_pure,
                                     branch="liquid", n_steps=n_newton_steps)
        out_V = learned_ln_phi_at_P(model_eos, proxy, T, P, y, h_1, h_2, k_12, Tc1, Tc2, Vc1, Vc2, is_pure,
                                     branch="vapor", n_steps=n_newton_steps)
        v_r_L, v_r_V = out_L["v_r"].detach(), out_V["v_r"].detach()
        rel_v_diff = (v_r_L - v_r_V).abs() / torch.minimum(v_r_L, v_r_V).clamp(min=1e-12)
        # a volume pinned against flash_proxy's hard clamp bounds
        # (V_R_CLAMP_MIN/MAX) can register as "distinct" from its partner
        # purely because of clamping, not because a real second root was
        # found - exposed by the first escape-jump smoke test, where P
        # rocketed to ~1e16 Pa while "distinct" fired. Require BOTH
        # volumes to sit comfortably inside the clamp range before trusting
        # distinctness at all.
        away_from_clamp = ((v_r_L > V_R_CLAMP_MIN * 1.5) & (v_r_L < V_R_CLAMP_MAX * 0.67) &
                            (v_r_V > V_R_CLAMP_MIN * 1.5) & (v_r_V < V_R_CLAMP_MAX * 0.67))
        distinct = (rel_v_diff > trivial_root_rel_tol) & away_from_clamp

        K = torch.exp((out_L["ln_phi"] - out_V["ln_phi"]).clamp(-30, 30)).detach()
        y_new_unnorm = K * x
        S = y_new_unnorm.sum(dim=1, keepdim=True)
        y_new = (y_new_unnorm / S.clamp(min=1e-12)).detach()

        # trivial (same-root) iterates never count as "improved" or
        # "converged" - their residual is treated as infinite for
        # bookkeeping purposes only (the actual P update below still
        # handles them, via the exploratory-jump branch)
        resid_raw = (S - 1.0).abs().detach()
        resid = torch.where(distinct, resid_raw, torch.full_like(resid_raw, float("inf")))
        improved = resid < S_best
        P_best = torch.where(improved, P, P_best).detach()
        S_best = torch.where(improved, resid, S_best).detach()
        v_r_L_best = torch.where(improved, v_r_L, v_r_L_best).detach()
        v_r_V_best = torch.where(improved, v_r_V, v_r_V_best).detach()
        newly_converged = (resid < tol) & (~converged)
        converged = converged | newly_converged

        # damped multiplicative update (only meaningful when distinct -
        # when S actually reflects phase-equilibrium information), clamped
        # to avoid runaway jumps on badly-behaved points
        damp = 0.5
        S_damped = 1.0 + damp * (S - 1.0)
        P_new_normal = torch.maximum(torch.minimum(P * S_damped, P * 3.0), torch.ones_like(P))
        # exploratory escape jump for trivial/degenerate iterates: S gives
        # no usable signal there, so grow geometrically in this point's
        # FIXED escape direction instead of trusting it - bounded to a
        # physically sane pressure range (10 Pa - 1e8 Pa) so a point that
        # genuinely never finds a second root escapes to "no solution
        # found" (P_best stays at its initial inf-residual placeholder)
        # rather than wandering to a meaningless extreme
        P_new_jump = torch.clamp(P * (3.0 ** escape_direction), min=10.0, max=1.0e8)
        P_new = torch.where(distinct, P_new_normal, P_new_jump).detach()
        # freeze already-converged (genuinely distinct-root) points at
        # their converged value; everyone else keeps moving
        P = torch.where(converged, P, P_new).detach()
        y = torch.where(converged, y, y_new).detach()

    v_r_rel_diff_best = (v_r_L_best - v_r_V_best).abs() / torch.minimum(v_r_L_best, v_r_V_best).clamp(min=1e-12)
    return {"P": P_best, "y": y, "S_residual": S_best, "converged": (S_best < tol),
            "v_r_L": v_r_L_best, "v_r_V": v_r_V_best, "v_r_rel_diff": v_r_rel_diff_best}


# ============================================================
# Backend 2: classical PR (analytic Cardano roots) - validation only
# ============================================================
def classical_ln_phi_at_P(T: torch.Tensor, P: torch.Tensor, z: torch.Tensor,
                           Tc: torch.Tensor, Pc: torch.Tensor, omega: torch.Tensor,
                           k_ij: torch.Tensor, branch: str) -> torch.Tensor:
    roots = solve_cubic_volume_roots_classical(T, P, z, Tc, Pc, omega, k_ij)
    Z = roots["Z_L"] if branch == "liquid" else roots["Z_V"]
    return pr_ln_phi(T, P, z, Tc, Pc, omega, k_ij, Z)


def bubble_point_solve_classical(T: torch.Tensor, x: torch.Tensor, Tc: torch.Tensor, Pc: torch.Tensor,
                                  omega: torch.Tensor, k_ij: torch.Tensor, P_init: torch.Tensor,
                                  y_init: torch.Tensor, n_outer: int = 100, tol: float = 1e-10) -> dict:
    """Same outer successive-substitution algorithm as
    bubble_point_solve_learned, but with an ANALYTIC (no Newton-on-volume
    needed) inner solve - used ONLY to validate the outer algorithm itself
    against an independent, closed-form-exact reference before trusting it
    on the learned model (see validate_real_flash_solver.py)."""
    P = P_init.clone()
    y = y_init.clone()
    P_best, S_best = P.clone(), torch.full_like(P, float("inf"))
    converged = torch.zeros_like(P, dtype=torch.bool)

    for _ in range(n_outer):
        ln_phi_L = classical_ln_phi_at_P(T, P, x, Tc, Pc, omega, k_ij, "liquid")
        ln_phi_V = classical_ln_phi_at_P(T, P, y, Tc, Pc, omega, k_ij, "vapor")
        K = torch.exp((ln_phi_L - ln_phi_V).clamp(-30, 30))
        y_new_unnorm = K * x
        S = y_new_unnorm.sum(dim=1, keepdim=True)
        y_new = y_new_unnorm / S.clamp(min=1e-12)

        resid = (S - 1.0).abs()
        improved = resid < S_best
        P_best = torch.where(improved, P, P_best)
        S_best = torch.where(improved, resid, S_best)
        newly_converged = (resid < tol) & (~converged)
        converged = converged | newly_converged

        P_new = torch.maximum(torch.minimum(P * S, P * 3.0), torch.ones_like(P))
        P = torch.where(converged, P, P_new)
        y = torch.where(converged, y, y_new)

    return {"P": P_best, "y": y, "S_residual": S_best, "converged": (S_best < tol)}
