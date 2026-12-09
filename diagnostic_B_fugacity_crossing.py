"""
Diagnostic B (second-opinion consult, 2026-10-18): fugacity-pressure
crossing check. Same two (fluid, T) points as Diagnostic A. For a sweep
of trial pressures, brute-force-bracket the smallest-volume ("liquid")
and largest-volume ("vapor") roots of P_model(v_r) = P_trial directly on
the dense v_r grid already computed in Diagnostic A (no Newton solver -
deliberately avoiding the eval-time solver's own pathology so this
diagnostic measures the POTENTIAL, not the solver), evaluate ln_phi at
each root via the model's existing autograd machinery, and plot
Delta_ln_phi = ln_phi_L - ln_phi_V against P_trial. In classical
thermodynamics this crosses zero exactly once, at P_sat.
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
from diagnostic_A_isotherm_topography import find_closest_real_point  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from rdkit_featurizer import molecule_to_graph  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
from train_stage1 import ModelBundle, MODELS_DIR  # noqa: E402

torch.set_num_threads(1)

OUT_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "results"
FIG_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"


def model_P_curve(model, h_1, k_12, T_r, Tc, Vc, v_r_grid):
    n = len(v_r_grid)
    v_r_t = torch.tensor(v_r_grid, dtype=torch.float32).unsqueeze(1)
    T_r_t = torch.full((n, 1), T_r, dtype=torch.float32)
    z_t = torch.cat([torch.ones(n, 1), torch.zeros(n, 1)], dim=1)
    h1_rep, h2_rep, k12_rep = h_1.repeat(n, 1), h_1.repeat(n, 1), k_12.repeat(n, 1)
    Tc_mix = torch.full((n, 1), Tc, dtype=torch.float32)
    Vc_mix = torch.full((n, 1), Vc, dtype=torch.float32)
    out = model.eos.forward_properties(T_r_t, v_r_t, z_t, h1_rep, h2_rep, k12_rep, Tc_mix, Vc_mix)
    return out["P"].detach().squeeze(1).numpy()


def ln_phi_at_v_r(model, h_1, k_12, T_r, Tc, Vc, v_r_scalar: float) -> float:
    v_r_t = torch.tensor([[v_r_scalar]], dtype=torch.float32)
    T_r_t = torch.tensor([[T_r]], dtype=torch.float32)
    z_t = torch.tensor([[1.0, 0.0]])
    Tc_mix = torch.tensor([[Tc]]); Vc_mix = torch.tensor([[Vc]])
    out = model.eos.forward_properties(T_r_t, v_r_t, z_t, h_1, h_1, k_12, Tc_mix, Vc_mix)
    return out["ln_phi"][0, 0].item()


def bracket_roots(v_r_grid: np.ndarray, P_grid: np.ndarray, P_trial: float) -> tuple[float | None, float | None]:
    """Smallest-v_r (liquid-side) and largest-v_r (vapor-side) crossings of
    P_grid(v_r) = P_trial, found by sign-change + linear interpolation on
    the fixed grid - brute-force, deliberately not a Newton solve."""
    diff = P_grid - P_trial
    sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sign_changes) == 0:
        return None, None
    iL = sign_changes[0]
    iV = sign_changes[-1]
    vL = np.interp(0, [diff[iL], diff[iL + 1]], [v_r_grid[iL], v_r_grid[iL + 1]])
    vV = np.interp(0, [diff[iV], diff[iV + 1]], [v_r_grid[iV], v_r_grid[iV + 1]])
    return float(vL), float(vV)


def main() -> int:
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    model = ModelBundle()
    ckpt = torch.load(str(MODELS_DIR / "ensemble" / "member_0.pt"), map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()

    v_r_grid = np.logspace(np.log10(0.35), np.log10(100.0), 2000)
    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))

    for ax, fluid in zip(axes, ["n-octane", "R152a"]):
        point = find_closest_real_point(dataset, fluid, target_T_r=0.70)
        meta = dataset.fluid_meta[fluid]
        Tc, Vc = meta["Tc"], meta["Vc"]
        T_r = point["T"] / Tc
        P_exp = point["P_exp"]

        g = Batch.from_data_list([molecule_to_graph(meta["smiles"])])
        h_1 = model.gnn(g.x, g.edge_index, g.edge_attr, g.batch)
        k_12 = model.gsml(h_1, h_1)

        P_curve = model_P_curve(model, h_1, k_12, T_r, Tc, Vc, v_r_grid)

        P_trials = np.linspace(0.1 * P_exp, 5.0 * P_exp, 200)
        delta_ln_phi = np.full(200, np.nan)
        for i, P_trial in enumerate(P_trials):
            vL, vV = bracket_roots(v_r_grid, P_curve, P_trial)
            if vL is None or vV is None or vL == vV:
                continue
            ln_phi_L = ln_phi_at_v_r(model, h_1, k_12, T_r, Tc, Vc, vL)
            ln_phi_V = ln_phi_at_v_r(model, h_1, k_12, T_r, Tc, Vc, vV)
            delta_ln_phi[i] = ln_phi_L - ln_phi_V

        valid = ~np.isnan(delta_ln_phi)
        crossings = []
        dlp = delta_ln_phi[valid]
        Pv = P_trials[valid]
        sign_changes = np.where(np.diff(np.sign(dlp)) != 0)[0]
        for idx in sign_changes:
            P_cross = np.interp(0, [dlp[idx], dlp[idx + 1]], [Pv[idx], Pv[idx + 1]])
            crossings.append(float(P_cross))

        if len(crossings) == 0:
            diagnosis = "never crosses zero - no phase transition admitted in this P range"
        elif len(crossings) == 1:
            rel_err = abs(crossings[0] - P_exp) / P_exp
            diagnosis = f"single crossing at P={crossings[0]:.1f} Pa, rel. error vs P_exp = {100*rel_err:.1f}%"
        else:
            diagnosis = f"{len(crossings)} crossings (non-monotonic Delta_ln_phi): {crossings}"

        results[fluid] = {"T_r": T_r, "P_exp": P_exp, "n_crossings": len(crossings),
                           "crossings_Pa": crossings, "diagnosis": diagnosis}
        print(f"[{fluid}] T_r={T_r:.4f}, P_exp={P_exp:.1f} Pa -> {diagnosis}")

        ax.plot(P_trials, delta_ln_phi, color="#2a78d6", lw=1.6)
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(P_exp, color="#e34948", lw=1.2, ls=":", label=f"$P_{{exp}}$={P_exp:.0f} Pa")
        for c in crossings:
            ax.axvline(c, color="#2a9d4a", lw=1.0, ls="-.")
        ax.set_xlabel("$P_{trial}$ (Pa)")
        ax.set_ylabel(r"$\Delta\ln\phi = \ln\phi^L - \ln\phi^V$")
        ax.set_title(f"{fluid}, $T_r$={T_r:.3f}")
        ax.legend(fontsize=8, frameon=False)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "diagnostic_B_fugacity_crossing.pdf")
    fig.savefig(FIG_DIR / "diagnostic_B_fugacity_crossing.png", dpi=150)
    with open(OUT_DIR / "diagnostic_B_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {FIG_DIR / 'diagnostic_B_fugacity_crossing.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
