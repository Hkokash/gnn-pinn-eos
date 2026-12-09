"""
Diagnostic A (second-opinion consult, 2026-10-18): 1D isotherm topography
and Maxwell equal-area check. For one trained ensemble member (seed 101,
member_0 of the production ensemble), at a fixed reduced temperature,
sweep reduced volume v_r on a dense log-spaced grid and evaluate the
model's own pressure P_model(v_r) via its existing autograd machinery
(UnifiedNeuralEoS.forward_properties) - no training, no new code paths,
just reading off what the model has already learned.

Answers: does P_model(v_r) have a single, well-formed van der Waals loop
(one local max, one local min, both at physically sane densities), and
if so, does the equal-area (Maxwell) pressure on THAT curve land near the
real experimental saturation pressure, or somewhere else entirely?

Two held-out fluids, chosen because both have real pure-saturation test
points near the target reduced temperature:
  - n-octane (hydrocarbon), closest held-out test point at T_r=0.7002
  - R152a (fluorocarbon), closest held-out test point at T_r=0.6384
    (R152a's held-out test points never reach T_r=0.70 - using its own
    highest available point rather than extrapolating to an untested T_r)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experimental_dataset import ExperimentalVLEDataset  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from rdkit_featurizer import molecule_to_graph  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
from train_stage1 import ModelBundle, MODELS_DIR  # noqa: E402

torch.set_num_threads(1)  # reproducibility (see run_real_flash_on_heldout.py)

OUT_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "results"
FIG_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"
R_GAS = 8.31446261815324

TARGETS = {
    "n-octane": None,   # filled in from the real held-out point closest to Tr=0.70
    "R152a": None,
}


def pr_pressure(T: float, v: np.ndarray, Tc: float, Pc: float, omega: float) -> np.ndarray:
    """Standard analytic Peng-Robinson P(v) at fixed T, for reference only
    (Eq. methodology.tex sec:pr-eos) - independent of the learned model."""
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega ** 2
    a = 0.45724 * R_GAS ** 2 * Tc ** 2 / Pc * (1 + kappa * (1 - np.sqrt(T / Tc))) ** 2
    b = 0.07780 * R_GAS * Tc / Pc
    return R_GAS * T / (v - b) - a / (v * (v + b) + b * (v - b))


def find_closest_real_point(dataset, fluid: str, target_T_r: float) -> dict:
    is_pure = dataset.is_pure & (dataset.fluid_1 == fluid)
    idx = np.where(is_pure)[0]
    Tc = dataset.fluid_meta[fluid]["Tc"]
    T_r_all = dataset.T[idx] / Tc
    best = idx[np.argmin(np.abs(T_r_all - target_T_r))]
    return {"T": float(dataset.T[best]), "P_exp": float(dataset.P[best]), "T_r": float(dataset.T[best] / Tc)}


def equal_area_pressure(v_r_grid: np.ndarray, P_grid: np.ndarray) -> tuple[float, float, float] | None:
    """Numerically finds v_r^L, v_r^V, P_Maxwell such that
    integral_{v_r^L}^{v_r^V} (P(v_r) - P_Maxwell) dv_r = 0 and
    P(v_r^L) = P(v_r^V) = P_Maxwell, by bisection on P_Maxwell within the
    loop's local max/min range, re-finding the two outer bracketing roots
    at each trial P_Maxwell via sign-change search on the grid (no Newton
    solver - the grid is dense enough, and robustness to solver pathology
    is exactly what this diagnostic is checking for elsewhere)."""
    # locate the local max (bubble point side) and local min (dew point side)
    dP = np.diff(P_grid)
    sign_changes = np.where(np.diff(np.sign(dP)) != 0)[0]
    if len(sign_changes) < 2:
        return None  # no loop (monotonic) - Pathology 2
    # first sign change from + to - is the local max; take the LAST local
    # min after it as the local min (handles >2 extrema defensively, though
    # Pathology 1 below flags that case separately)
    local_max_idx = sign_changes[0] + 1
    local_min_idx = sign_changes[-1] + 1
    P_max, P_min = P_grid[local_max_idx], P_grid[local_min_idx]
    if P_min >= P_max:
        return None

    def residual(P_try):
        # bracket v_r^L in [0, local_max_idx], v_r^V in [local_min_idx, end]
        left = P_grid[:local_max_idx + 1] - P_try
        right = P_grid[local_min_idx:] - P_try
        sl = np.where(np.diff(np.sign(left)) != 0)[0]
        sr = np.where(np.diff(np.sign(right)) != 0)[0]
        if len(sl) == 0 or len(sr) == 0:
            return None, None, None
        iL = sl[0]
        iV = local_min_idx + sr[-1]
        vL = np.interp(0, [left[iL], left[iL + 1]], [v_r_grid[iL], v_r_grid[iL + 1]])
        vV = np.interp(0, [right[sr[-1]], right[sr[-1] + 1]],
                        [v_r_grid[local_min_idx + sr[-1]], v_r_grid[local_min_idx + sr[-1] + 1]])
        mask = (v_r_grid >= vL) & (v_r_grid <= vV)
        area = np.trapz(P_grid[mask] - P_try, v_r_grid[mask])
        return area, vL, vV

    lo, hi = P_min, P_max
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        area, vL, vV = residual(mid)
        if area is None:
            return None
        if area > 0:
            lo = mid
        else:
            hi = mid
    area, vL, vV = residual(0.5 * (lo + hi))
    return vL, vV, 0.5 * (lo + hi)


def main() -> int:
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    model = ModelBundle()
    ckpt = torch.load(str(MODELS_DIR / "ensemble" / "member_0.pt"), map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()

    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, fluid in zip(axes, ["n-octane", "R152a"]):
        point = find_closest_real_point(dataset, fluid, target_T_r=0.70)
        meta = dataset.fluid_meta[fluid]
        Tc, Pc, omega = meta["Tc"], meta["Pc"], meta["omega"]
        T_abs = point["T"]
        T_r = T_abs / Tc

        g = Batch.from_data_list([molecule_to_graph(meta["smiles"])])
        h_1 = model.gnn(g.x, g.edge_index, g.edge_attr, g.batch)
        h_2 = h_1  # pure fluid: z_2=0 kills every h_2-dependent term exactly
        k_12 = model.gsml(h_1, h_1)

        v_r_grid = np.logspace(np.log10(0.35), np.log10(100.0), 2000)
        v_r_t = torch.tensor(v_r_grid, dtype=torch.float32).unsqueeze(1)
        n = len(v_r_grid)
        T_r_t = torch.full((n, 1), T_r, dtype=torch.float32)
        z_t = torch.cat([torch.ones(n, 1), torch.zeros(n, 1)], dim=1)
        h1_rep = h_1.repeat(n, 1)
        h2_rep = h_1.repeat(n, 1)
        k12_rep = k_12.repeat(n, 1)
        Tc_mix = torch.full((n, 1), Tc, dtype=torch.float32)
        Vc_mix = torch.full((n, 1), meta["Vc"], dtype=torch.float32)

        # NOT wrapped in torch.no_grad(): forward_properties needs an active
        # autograd context for its internal dP/dv_r double-backward (see
        # real_flash_solver.py's bubble_point_solve_learned_tbptt docstring
        # for the exact same lesson hit earlier this project) - we just
        # never call .backward() ourselves, so nothing is trained here.
        out = model.eos.forward_properties(T_r_t, v_r_t, z_t, h1_rep, h2_rep, k12_rep, Tc_mix, Vc_mix)
        P_model = out["P"].detach().squeeze(1).numpy()

        v_abs_grid = v_r_grid * meta["Vc"]
        P_pr = pr_pressure(T_abs, v_abs_grid, Tc, Pc, omega)

        ea = equal_area_pressure(v_r_grid, P_model)
        n_extrema = len(np.where(np.diff(np.sign(np.diff(P_model))) != 0)[0])

        pathology = "unknown"
        P_maxwell = None
        if n_extrema == 0:
            pathology = "Pathology 2 (monotonic, no loop)"
        elif n_extrema > 2:
            pathology = f"Pathology 1 (spurious extrema: {n_extrema} sign changes)"
        elif ea is not None:
            _, _, P_maxwell = ea
            rel_err = abs(P_maxwell - point["P_exp"]) / point["P_exp"]
            pathology = f"clean single loop; Maxwell P vs P_exp rel. error = {100*rel_err:.1f}%"
        else:
            pathology = "clean extrema count but equal-area bisection failed"

        results[fluid] = {
            "T_K": T_abs, "T_r": T_r, "P_exp": point["P_exp"],
            "n_extrema_sign_changes": int(n_extrema),
            "P_maxwell": P_maxwell, "diagnosis": pathology,
        }
        print(f"[{fluid}] T={T_abs:.2f}K (Tr={T_r:.4f}), P_exp={point['P_exp']:.1f} Pa -> {pathology}")

        ax.plot(v_r_grid, P_model, color="#2a78d6", lw=1.6, label="Model $P(v_r)$ (this work)")
        ax.plot(v_r_grid, P_pr, color="#888888", lw=1.2, ls="--", label="Analytic PR $P(v_r)$")
        ax.axhline(point["P_exp"], color="#e34948", lw=1.2, ls=":", label=f"$P_{{exp}}$={point['P_exp']:.0f} Pa")
        if P_maxwell is not None:
            ax.axhline(P_maxwell, color="#2a9d4a", lw=1.2, ls="-.", label=f"Maxwell $P$={P_maxwell:.0f} Pa")
        ax.set_xscale("log")
        sign_P = np.sign(P_model)
        if np.any(sign_P < 0) and np.any(sign_P > 0):
            ax.set_yscale("symlog")
        else:
            ax.set_yscale("log")
        ax.set_xlabel("$v_r$"); ax.set_ylabel("$P$ (Pa)")
        ax.set_title(f"{fluid}, $T_r$={T_r:.3f}")
        ax.legend(fontsize=7.5, frameon=False)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "diagnostic_A_isotherm_topography.pdf")
    fig.savefig(FIG_DIR / "diagnostic_A_isotherm_topography.png", dpi=150)

    with open(OUT_DIR / "diagnostic_A_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {FIG_DIR / 'diagnostic_A_isotherm_topography.pdf'}")
    print(f"wrote {OUT_DIR / 'diagnostic_A_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
