"""
FPE round-1 review response: corrected version of pxy_diagram.pdf for the
R152a(1) + n-butane(2) isotherm at T=313.2 K, using the genuine (non-
circular) bubble-point flash solver instead of the old Newton-residual-
against-P_exp evaluation. Filters the held-out test split down to this
specific isotherm's points (by fluid pair and temperature), then runs
the already-validated solver (real_flash_solver.py) with a warm start,
exactly matching the headline condition used throughout this revision.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
# see run_real_flash_on_heldout.py's matching comment: the chaotic
# escape-jump mechanism in bubble_point_solve_learned amplifies ordinary
# multi-threaded-BLAS nondeterminism into different results per run -
# pin to single-threaded so this figure's numbers are reproducible.
torch.set_num_threads(1)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from real_flash_solver import bubble_point_solve_learned  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"
TARGET_FLUID_1 = "R152a"
TARGET_FLUID_2 = "n-butane"
TARGET_T = 313.2


def main() -> int:
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    # same filter as the original make_pxy_figure.py: binary-only, exact
    # fluid pair, T rounded to 0.1K (not a loose tolerance window) - an
    # earlier version of this script used a looser filter (fluid_1 only,
    # +/-0.5K tolerance) that silently pulled in points from OTHER R152a
    # pairs/isotherms, inflating n from 27 to 36 and corrupting the figure
    is_r152a_butane = (
        (~dataset.is_pure)
        & (dataset.fluid_1 == TARGET_FLUID_1)
        & (dataset.fluid_2 == TARGET_FLUID_2)
        & (np.round(dataset.T, 1) == TARGET_T)
    )
    idx = np.where(is_r152a_butane)[0]
    print(f"found {len(idx)} points for R152a isotherm near T={TARGET_T} K")
    if len(idx) == 0:
        print("no matching points - check fluid label / temperature filter")
        return 1
    sub = dataset.restrict_to_indices(idx)

    loader = DataLoader(sub, batch_size=len(sub), shuffle=False, collate_fn=collate_experimental)
    ensemble = EnsembleNeuralEoS()
    batch = next(iter(loader))

    T = batch["T_r_L"] * batch["T_c_mix_x"]
    Tc1, Tc2 = batch["Tc"][:, 0:1], batch["Tc"][:, 1:2]
    x, y_exp, P_exp = batch["x"], batch["y"], batch["P_exp"]
    g1, g2 = batch["batch_g1"], batch["batch_g2"]
    is_pure = torch.zeros(len(sub), 1, dtype=torch.bool)  # this isotherm is all binary points

    fluid_2_lookup = np.where(sub.is_pure, sub.fluid_1, sub.fluid_2)
    Vc1 = torch.tensor([sub.fluid_meta[f]["Vc"] for f in sub.fluid_1], dtype=torch.float32).unsqueeze(1)
    Vc2 = torch.tensor([sub.fluid_meta[f]["Vc"] for f in fluid_2_lookup], dtype=torch.float32).unsqueeze(1)

    embeds = ensemble.embed(g1, g2)
    P_members, y_members = [], []
    for model, proxy, e in zip(ensemble.models, ensemble.proxies, embeds):
        result = bubble_point_solve_learned(
            model.eos, proxy, T, x, e["h_1"], e["h_2"], e["k_12"],
            Tc1, Tc2, Vc1, Vc2, is_pure, P_exp.clone(), y_exp.clone(),
            n_outer=60, tol=1e-6, n_newton_steps=10,
        )
        P_members.append(result["P"]); y_members.append(result["y"])
    P_stack = torch.stack(P_members, dim=0)
    y_stack = torch.stack(y_members, dim=0)
    P_mean, P_std = P_stack.mean(dim=0).squeeze(1).numpy(), P_stack.std(dim=0, unbiased=True).squeeze(1).numpy()
    y1_mean = y_stack[:, :, 0].mean(dim=0).numpy()
    y1_std = y_stack[:, :, 0].std(dim=0, unbiased=True).numpy()

    x1 = x[:, 0].numpy()
    y1_exp = y_exp[:, 0].numpy()
    P_exp_np = P_exp.squeeze(1).numpy()

    order_x = np.argsort(x1)
    order_y = np.argsort(y1_exp)

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 8), sharex=False)
    ax = axes[0]
    ax.scatter(x1, P_exp_np, facecolors="none", edgecolors="black", s=30, label="Experimental")
    ax.errorbar(x1[order_x], P_mean[order_x], yerr=P_std[order_x], fmt="o-", color="#2a78d6",
                markersize=4, capsize=2, label="Genuine flash solve (warm start)")
    ax.set_xlabel("$x_1$ (R152a, liquid)", fontsize=10.5)
    ax.set_ylabel("Pressure (Pa)", fontsize=10.5)
    ax.legend(fontsize=8.5, frameon=False)
    ax.set_title(f"Liquid branch, R152a(1) + $n$-butane(2), T={TARGET_T} K ($n$={len(idx)})", fontsize=10)

    ax = axes[1]
    ax.scatter(y1_exp, P_exp_np, facecolors="none", edgecolors="black", s=30, label="Experimental")
    ax.errorbar(y1_mean[order_y], P_mean[order_y], yerr=P_std[order_y], fmt="o-", color="#e34948",
                markersize=4, capsize=2, label="Genuine flash solve (warm start)")
    ax.set_xlabel("$y_1$ (R152a, vapor)", fontsize=10.5)
    ax.set_ylabel("Pressure (Pa)", fontsize=10.5)
    ax.legend(fontsize=8.5, frameon=False)
    ax.set_title("Vapor branch", fontsize=10)

    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "corrected_pxy_diagram.pdf")
    fig.savefig(OUT_DIR / "corrected_pxy_diagram.png", dpi=150)

    rel_err = np.abs(P_mean - P_exp_np) / P_exp_np
    print(f"wrote {OUT_DIR / 'corrected_pxy_diagram.pdf'}  "
          f"median rel. pressure error = {100*np.median(rel_err):.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
