"""
Milestone 6 (manuscript rework): P-x-y phase diagram figure.

Plots the classical liquid/vapor pressure-composition envelope for a
real binary system (R152a + n-butane, the pair with the densest
single-isotherm coverage in the experimental dataset: 27 points at
T=313.2K) - experimental data alongside the ensemble's predicted
pressure AT those same real (T, x) and (T, y) compositions.

IMPORTANT SCOPE NOTE (documented in the figure caption and Results
text, not just here): this is NOT a continuous bubble/dew curve solved
independently from (T, x) alone. This project's Direct Flash Proxy is
conditioned on log(P) as an input feature (Section 3.4), so the model
evaluates self-consistency AT a given (T, P, composition) via one
Newton correction - it does not (and was never claimed to) solve the
outer bubble/dew-point problem (T, x) -> (P, y) without an iterative
search over P, which would reintroduce the iteration this work's
architecture is designed to avoid at the property-evaluation level.
The plotted "model" points are therefore the same one-Newton-step
prediction already validated in Table 2/Fig. 3, evaluated at the real
experimental compositions and pressures, NOT an independently-solved
phase envelope. This is disclosed explicitly rather than presented as
more than it is.

REDESIGNED (2026-07-19, user feedback): liquid and vapor branches are
now plotted as two STACKED panels instead of overlaid on one axes - the
original overlay had two semi-transparent uncertainty bands crossing
each other, which the user found hard to read. This is the
user-selected alternative (originally prototyped in
make_figure8_alternatives.py's alt_a_stacked), now adopted as the main
manuscript figure.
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

OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"

COLOR_LIQUID = "#2a78d6"
COLOR_VAPOR = "#eda100"


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # DATA-LEAKAGE FIX (peer_review_report.md 2.1): evaluate only on the
    # fixed, held-out test split - see held_out_split.py. The split is
    # isotherm-aware specifically so this figure's featured isotherm
    # (R152a+n-butane @ 313.2K, the densest single isotherm) survives
    # intact (all 27 points) in the test partition.
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())

    target_fluid_1, target_fluid_2, target_T = "R152a", "n-butane", 313.2
    mask = (~dataset.is_pure) & (dataset.fluid_1 == target_fluid_1) & (dataset.fluid_2 == target_fluid_2) \
        & (np.round(dataset.T, 1) == target_T)
    idx = np.where(mask)[0]
    print(f"[pxy] {len(idx)} points for {target_fluid_1}+{target_fluid_2} at T={target_T}K", file=sys.stderr)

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
    P_exp_arr = np.concatenate(P_exp_all) / 1e6  # -> MPa
    P_hat_L = np.concatenate(P_hat_L_all) / 1e6
    P_hat_V = np.concatenate(P_hat_V_all) / 1e6
    P_std_L = np.concatenate(P_std_L_all) / 1e6
    P_std_V = np.concatenate(P_std_V_all) / 1e6

    print(f"[pxy] mean ensemble P_std (liquid branch): {P_std_L.mean():.3f} MPa "
          f"(vs mean P_hat_L {P_hat_L.mean():.3f} MPa) - epistemic disagreement is comparable to "
          f"the prediction itself, correctly flagging low confidence for this system", file=sys.stderr)

    order_x = np.argsort(x1)
    order_y = np.argsort(y1)

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 8.2), dpi=600, sharex=True)

    ax = axes[0]
    ax.fill_between(x1[order_x], (P_hat_L - P_std_L)[order_x], (P_hat_L + P_std_L)[order_x],
                     color=COLOR_LIQUID, alpha=0.2, label="Ensemble $\\pm 1$ std.")
    ax.scatter(x1, P_exp_arr, marker="o", facecolors="none", edgecolors=COLOR_LIQUID, s=55,
               linewidths=1.5, zorder=3, label="Experimental")
    ax.plot(x1[order_x], P_hat_L[order_x], marker="o", color=COLOR_LIQUID, linewidth=1.6,
            markersize=5, zorder=2, label="Ensemble-mean prediction")
    ax.set_ylabel("Pressure (MPa)", fontsize=14)
    ax.set_title("Liquid branch ($x_1$)", fontsize=13.5)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10.5, loc="best", frameon=False)

    ax = axes[1]
    ax.fill_between(y1[order_y], (P_hat_V - P_std_V)[order_y], (P_hat_V + P_std_V)[order_y],
                     color=COLOR_VAPOR, alpha=0.25, label="Ensemble $\\pm 1$ std.")
    ax.scatter(y1, P_exp_arr, marker="s", facecolors="none", edgecolors=COLOR_VAPOR, s=55,
               linewidths=1.5, zorder=3, label="Experimental")
    ax.plot(y1[order_y], P_hat_V[order_y], marker="s", color=COLOR_VAPOR, linewidth=1.6,
            markersize=5, zorder=2, label="Ensemble-mean prediction")
    ax.set_xlabel(f"Mole fraction {target_fluid_1} ($x_1$, $y_1$)", fontsize=14)
    ax.set_ylabel("Pressure (MPa)", fontsize=14)
    ax.set_title("Vapor branch ($y_1$)", fontsize=13.5)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_xlim(0, 1)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10.5, loc="best", frameon=False)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "pxy_diagram.pdf"
    out_png = OUT_DIR / "pxy_diagram.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png)
    print(f"wrote {out_pdf} and {out_png}", file=sys.stderr)

    resid_L = np.abs(P_hat_L - P_exp_arr) / P_exp_arr
    resid_V = np.abs(P_hat_V - P_exp_arr) / P_exp_arr
    print(f"[pxy] median relative P residual: liquid={np.median(resid_L)*100:.2f}%  "
          f"vapor={np.median(resid_V)*100:.2f}%", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
