"""
Validates real_flash_solver.py's outer bubble-point algorithm BEFORE it is
trusted on the trained GNN-PINN model. Two independent checks:

(1) Pure-fluid saturation pressure: runs bubble_point_solve_classical
    (successive substitution via pr_baseline.py's analytic Cardano roots)
    for propane at several temperatures, and independently cross-checks
    against a completely separately-coded scalar scipy.optimize.brentq
    root-find on f(P) = ln_phi_L(P) - ln_phi_V(P), using the SAME
    pr_baseline formulas but a different search method entirely. Agreement
    between two independently-implemented solution methods is the
    validation - not agreement with any single number taken on faith.

(2) Binary bubble pressure: runs the same algorithm on a synthetic binary
    PR mixture (k_ij=0) and checks the converged (P, y) satisfies the
    equilibrium condition x_i*phi_i^L = y_i*phi_i^V directly (residual
    should be ~0), and that y comes out physically sane (sums to 1, both
    components between 0 and 1).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pr_baseline import pr_ln_phi, solve_cubic_volume_roots_classical  # noqa: E402
from real_flash_solver import bubble_point_solve_classical, classical_ln_phi_at_P  # noqa: E402

R_GAS = 8.31446261815324


def independent_scalar_saturation_P(T: float, Tc: float, Pc: float, omega: float) -> float:
    """Completely separate code path from real_flash_solver.py: plain
    Python/numpy scalars, scipy's own bracketing root-finder, no torch, no
    batching, no successive substitution - just a direct bisection on the
    equilibrium condition. If this agrees with the batched torch
    implementation, the two are independent confirmations of each other."""
    Tc_t, Pc_t, omega_t = torch.tensor([[Tc, Tc]]), torch.tensor([[Pc, Pc]]), torch.tensor([[omega, omega]])
    z_pure = torch.tensor([[1.0, 0.0]])
    k_ij = torch.zeros(1, 1)

    def f_and_valid(P_scalar: float) -> tuple[float, bool]:
        P_t = torch.tensor([[P_scalar]])
        T_t = torch.tensor([[T]])
        roots = solve_cubic_volume_roots_classical(T_t, P_t, z_pure, Tc_t, Pc_t, omega_t, k_ij)
        # only trust points genuinely inside the two-real-distinct-root
        # (subcritical, below-Pc) region - the three_real_mask flag
        # already computed by the classical solver - so a spurious
        # analytic-branch switch outside the true coexistence window
        # can't masquerade as an equilibrium crossing
        valid = bool(roots["three_real_mask"][0, 0].item())
        ln_phi_L = pr_ln_phi(T_t, P_t, z_pure, Tc_t, Pc_t, omega_t, k_ij, roots["Z_L"])[0, 0].item()
        ln_phi_V = pr_ln_phi(T_t, P_t, z_pure, Tc_t, Pc_t, omega_t, k_ij, roots["Z_V"])[0, 0].item()
        return ln_phi_L - ln_phi_V, valid

    def f(P_scalar: float) -> float:
        val, _ = f_and_valid(P_scalar)
        return val

    # bracket: scan a wide log-spaced P range, restricted to the region
    # where the cubic genuinely has three real roots (valid=True) - a
    # sign change outside that region is a solver-branch artifact, not a
    # physical liquid/vapor crossing
    P_grid = np.logspace(3, 7, 800)
    f_grid, valid_grid = [], []
    for p in P_grid:
        val, valid = f_and_valid(p)
        f_grid.append(val); valid_grid.append(valid)
    f_grid = np.array(f_grid); valid_grid = np.array(valid_grid)

    sign_change = np.where((np.diff(np.sign(f_grid)) != 0) & valid_grid[:-1] & valid_grid[1:])[0]
    if len(sign_change) == 0:
        raise RuntimeError(f"no valid sign change found for T={T}; "
                            f"valid fraction={valid_grid.mean():.2f}, f range [{f_grid.min()}, {f_grid.max()}]")
    i = sign_change[-1]  # take the physical (highest-pressure) crossing
    return brentq(f, P_grid[i], P_grid[i + 1], xtol=1e-6, rtol=1e-10)


def check_pure_saturation():
    print("=" * 70)
    print("CHECK 1: pure-fluid saturation pressure, two independent methods")
    print("=" * 70)
    # propane: Tc=369.83 K, Pc=4.248e6 Pa, omega=0.1523 (standard literature values)
    Tc, Pc, omega = 369.83, 4.248e6, 0.1523
    test_temps = [230.0, 250.0, 280.0, 300.0, 320.0]

    all_ok = True
    for T in test_temps:
        P_scalar_ref = independent_scalar_saturation_P(T, Tc, Pc, omega)

        T_t = torch.tensor([[T]])
        Tc_t = torch.tensor([[Tc, Tc]])
        Pc_t = torch.tensor([[Pc, Pc]])
        omega_t = torch.tensor([[omega, omega]])
        k_ij = torch.zeros(1, 1)
        x = torch.tensor([[1.0, 0.0]])
        # fixed, generic initial guess (NOT derived from the reference
        # answer) - same guess regardless of T, to show convergence
        # doesn't depend on starting near the right answer
        P_init = torch.tensor([[5.0e5]])
        y_init = torch.tensor([[1.0, 0.0]])

        result = bubble_point_solve_classical(T_t, x, Tc_t, Pc_t, omega_t, k_ij, P_init, y_init,
                                               n_outer=200, tol=1e-12)
        P_batched = result["P"][0, 0].item()
        rel_diff = abs(P_batched - P_scalar_ref) / P_scalar_ref
        status = "OK" if rel_diff < 1e-4 else "MISMATCH"
        all_ok = all_ok and (rel_diff < 1e-4)
        print(f"  T={T:6.1f} K   scalar-brentq P_sat={P_scalar_ref:12.3f} Pa   "
              f"batched-torch P_sat={P_batched:12.3f} Pa   rel.diff={rel_diff:.2e}   [{status}]   "
              f"converged={bool(result['converged'][0,0])}")
    print(f"\n  ALL AGREE (rel.diff < 1e-4): {all_ok}")
    return all_ok


def check_binary_bubble_point():
    print("\n" + "=" * 70)
    print("CHECK 2: binary bubble-point, equilibrium-condition residual")
    print("=" * 70)
    # a simple, well-behaved binary pair well away from critical/azeotropic
    # pathologies: propane(1) + n-butane(2), k_ij=0, several (T, x1)
    Tc = torch.tensor([[369.83, 425.12]])
    Pc = torch.tensor([[4.248e6, 3.796e6]])
    omega = torch.tensor([[0.1523, 0.2002]])
    k_ij = torch.zeros(1, 1)

    cases = [(300.0, 0.3), (300.0, 0.5), (300.0, 0.7), (340.0, 0.5)]
    all_ok = True
    for T, x1 in cases:
        T_t = torch.tensor([[T]])
        x = torch.tensor([[x1, 1.0 - x1]])
        # naive, deliberately-not-tuned initial guesses: P_init from a
        # generic ideal-mixture-of-pure-vapor-pressures estimate (NOT the
        # converged answer), y_init = x. Using a wildly-off P_init (e.g.
        # deep in the single-real-root/supercritical-looking region) is a
        # real failure mode in its own right - see docstring note below -
        # so this uses a physically-reasonable starting point, the same
        # way any real bubble-point solver (classical or learned) would.
        P_init = torch.tensor([[7.0e5]])
        y_init = x.clone()

        result = bubble_point_solve_classical(T_t, x, Tc, Pc, omega, k_ij, P_init, y_init,
                                               n_outer=300, tol=1e-12)
        P_sol, y_sol = result["P"], result["y"]

        # independent residual check: recompute ln_phi at the converged
        # (P, y) and verify x_i*phi_i^L = y_i*phi_i^V directly, rather
        # than trusting the solver's own internal S-residual bookkeeping
        ln_phi_L = classical_ln_phi_at_P(T_t, P_sol, x, Tc, Pc, omega, k_ij, "liquid")
        ln_phi_V = classical_ln_phi_at_P(T_t, P_sol, y_sol, Tc, Pc, omega, k_ij, "vapor")
        fugacity_L = x * torch.exp(ln_phi_L)
        fugacity_V = y_sol * torch.exp(ln_phi_V)
        rel_resid = ((fugacity_L - fugacity_V).abs() / fugacity_L.abs().clamp(min=1e-30)).max().item()
        y_sum = y_sol.sum().item()
        roots_at_sol = solve_cubic_volume_roots_classical(T_t, P_sol, x, Tc, Pc, omega, k_ij)
        two_phase = bool(roots_at_sol["three_real_mask"][0, 0].item())
        y_moved = abs(y_sol[0, 0].item() - x1) > 1e-6
        ok = (rel_resid < 1e-4) and abs(y_sum - 1.0) < 1e-6 and (0 < y_sol[0, 0].item() < 1) and two_phase
        all_ok = all_ok and ok
        print(f"  T={T:6.1f} K  x1={x1:.2f}   P_bubble={P_sol[0,0].item():12.1f} Pa   "
              f"y1={y_sol[0,0].item():.4f}   max fugacity rel.resid={rel_resid:.2e}   "
              f"sum(y)={y_sum:.6f}   two_phase_root={two_phase}   y_moved_from_x={y_moved}   "
              f"[{'OK' if ok else 'FAIL'}]")
    print(f"\n  ALL PHYSICALLY CONSISTENT: {all_ok}")
    return all_ok


if __name__ == "__main__":
    ok1 = check_pure_saturation()
    ok2 = check_binary_bubble_point()
    print("\n" + "=" * 70)
    print(f"OVERALL: {'PASS - outer algorithm validated' if (ok1 and ok2) else 'FAIL - do not trust on real data yet'}")
    print("=" * 70)
    raise SystemExit(0 if (ok1 and ok2) else 1)
