"""
User-requested (2026-07-19): 2-3 alternative representations of the P-x-y
figure (Figure 8, pxy_diagram.pdf), saved OUTSIDE the manuscript
(06-review/figure-alternatives/) for the user to compare and choose from.
Reuses the exact same real evaluation as make_pxy_figure.py (R152a +
n-butane, T=313.2K, 27 points) - no new numbers, just different views.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[2] / "06-review" / "figure-alternatives"

COLOR_LIQUID = "#2a78d6"
COLOR_VAPOR = "#eda100"


def load_data():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    target_fluid_1, target_fluid_2, target_T = "R152a", "n-butane", 313.2
    mask = (~dataset.is_pure) & (dataset.fluid_1 == target_fluid_1) & (dataset.fluid_2 == target_fluid_2) \
        & (np.round(dataset.T, 1) == target_T)
    idx = np.where(mask)[0]
    subset = torch.utils.data.Subset(dataset, idx.tolist())
    loader = DataLoader(subset, batch_size=64, shuffle=False, collate_fn=collate_experimental)
    ensemble = EnsembleNeuralEoS().to(device)

    x1_all, y1_all, P_exp_all = [], [], []
    P_hat_L_all, P_hat_V_all, P_std_L_all, P_std_V_all = [], [], [], []
    for batch in loader:
        T_r_L = batch["T_r_L"].to(device); T_r_V = batch["T_r_V"].to(device)
        T_c_mix_x = batch["T_c_mix_x"].to(device); T_c_mix_y = batch["T_c_mix_y"].to(device)
        v_c_mix_x = batch["v_c_mix_x"].to(device); v_c_mix_y = batch["v_c_mix_y"].to(device)
        P_exp = batch["P_exp"].to(device)
        x = batch["x"].to(device); y = batch["y"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)
        out_L = ensemble.forward_at_experimental_point(T_r_L, P_exp, x, g1, g2, T_c_mix_x, v_c_mix_x)
        out_V = ensemble.forward_at_experimental_point(T_r_V, P_exp, y, g1, g2, T_c_mix_y, v_c_mix_y)
        x1_all.append(x[:, 0].detach().cpu().numpy())
        y1_all.append(y[:, 0].detach().cpu().numpy())
        P_exp_all.append(P_exp.squeeze(1).detach().cpu().numpy())
        P_hat_L_all.append(out_L["P_mean"].squeeze(1).detach().cpu().numpy())
        P_hat_V_all.append(out_V["P_mean"].squeeze(1).detach().cpu().numpy())
        P_std_L_all.append(out_L["P_std"].squeeze(1).detach().cpu().numpy())
        P_std_V_all.append(out_V["P_std"].squeeze(1).detach().cpu().numpy())

    x1 = np.concatenate(x1_all); y1 = np.concatenate(y1_all)
    P_exp_arr = np.concatenate(P_exp_all) / 1e6
    P_hat_L = np.concatenate(P_hat_L_all) / 1e6
    P_hat_V = np.concatenate(P_hat_V_all) / 1e6
    P_std_L = np.concatenate(P_std_L_all) / 1e6
    P_std_V = np.concatenate(P_std_V_all) / 1e6
    return x1, y1, P_exp_arr, P_hat_L, P_hat_V, P_std_L, P_std_V


def alt_a_stacked(x1, y1, P_exp, P_hat_L, P_hat_V, P_std_L, P_std_V):
    """Liquid and vapor branches on separate stacked panels instead of
    overlaid on one axes - removes the visual clutter of two shaded
    uncertainty bands overlapping each other."""
    order_x, order_y = np.argsort(x1), np.argsort(y1)
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 8.0), dpi=600, sharex=True)
    ax = axes[0]
    ax.fill_between(x1[order_x], (P_hat_L - P_std_L)[order_x], (P_hat_L + P_std_L)[order_x],
                     color=COLOR_LIQUID, alpha=0.2)
    ax.scatter(x1, P_exp, facecolors="none", edgecolors=COLOR_LIQUID, s=55, linewidths=1.5, zorder=3,
               label="Experimental")
    ax.plot(x1[order_x], P_hat_L[order_x], color=COLOR_LIQUID, marker="o", markersize=5, linewidth=1.6,
            zorder=2, label="Ensemble-mean prediction")
    ax.set_ylabel("Pressure (MPa)", fontsize=14)
    ax.set_title("Liquid branch ($x_1$)", fontsize=13.5)
    ax.tick_params(labelsize=12)
    ax.grid(True, linestyle="-", linewidth=0.6, color="0.85")
    ax.legend(fontsize=10.5, frameon=False)

    ax = axes[1]
    ax.fill_between(y1[order_y], (P_hat_V - P_std_V)[order_y], (P_hat_V + P_std_V)[order_y],
                     color=COLOR_VAPOR, alpha=0.25)
    ax.scatter(y1, P_exp, facecolors="none", edgecolors=COLOR_VAPOR, s=55, linewidths=1.5, zorder=3,
               label="Experimental")
    ax.plot(y1[order_y], P_hat_V[order_y], color=COLOR_VAPOR, marker="s", markersize=5, linewidth=1.6,
            zorder=2, label="Ensemble-mean prediction")
    ax.set_xlabel("Mole fraction R152a", fontsize=14)
    ax.set_ylabel("Pressure (MPa)", fontsize=14)
    ax.set_title("Vapor branch ($y_1$)", fontsize=13.5)
    ax.tick_params(labelsize=12)
    ax.set_xlim(0, 1)
    ax.grid(True, linestyle="-", linewidth=0.6, color="0.85")
    ax.legend(fontsize=10.5, frameon=False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig8_alt_A_stacked_branches.png")
    plt.close(fig)


def alt_b_error_bars(x1, y1, P_exp, P_hat_L, P_hat_V, P_std_L, P_std_V):
    """Same overlaid layout as the original, but with discrete error bars
    at each real data point instead of a continuous interpolated shaded
    band - avoids implying a smooth uncertainty envelope between the
    sparse (27-point) real measurements."""
    order_x, order_y = np.argsort(x1), np.argsort(y1)
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=600)
    ax.errorbar(x1[order_x], P_hat_L[order_x], yerr=P_std_L[order_x], fmt="o-", color=COLOR_LIQUID,
                markersize=5, linewidth=1.4, capsize=3, label="Ensemble prediction $\\pm 1$ std (liquid)")
    ax.errorbar(y1[order_y], P_hat_V[order_y], yerr=P_std_V[order_y], fmt="s-", color=COLOR_VAPOR,
                markersize=5, linewidth=1.4, capsize=3, label="Ensemble prediction $\\pm 1$ std (vapor)")
    ax.scatter(x1, P_exp, facecolors="none", edgecolors=COLOR_LIQUID, s=60, linewidths=1.6, zorder=3,
               label="Experimental (liquid, $x_1$)")
    ax.scatter(y1, P_exp, facecolors="none", edgecolors=COLOR_VAPOR, s=60, linewidths=1.6, marker="s",
               zorder=3, label="Experimental (vapor, $y_1$)")
    ax.set_xlabel("Mole fraction R152a ($x_1$, $y_1$)", fontsize=14)
    ax.set_ylabel("Pressure (MPa)", fontsize=14)
    ax.set_title("R152a (1) + $n$-butane (2), $T=313.2$ K", fontsize=13.5)
    ax.tick_params(labelsize=12)
    ax.set_xlim(0, 1)
    ax.grid(True, linestyle="-", linewidth=0.6, color="0.85")
    ax.legend(fontsize=9, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig8_alt_B_discrete_errorbars.png")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    alt_a_stacked(*data)
    alt_b_error_bars(*data)
    print(f"wrote 2 alternatives to {OUT_DIR}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
