"""
User-requested (2026-07-19): 2-3 alternative representations of the main
parity figure (Figure 6, parity_plot.pdf), saved OUTSIDE the manuscript
(06-review/figure-alternatives/) for the user to compare and choose from -
not automatically added to the paper. Reuses the same real evaluation
data as make_parity_figure.py (diagnostic_per_point.csv), no new numbers.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "diagnostic_per_point.csv"
OUT_DIR = Path(__file__).resolve().parents[2] / "06-review" / "figure-alternatives"

FLUID_COLORS = {
    "cyclopentane": "#2a78d6", "neopentane": "#1baf7a", "n-octane": "#eda100",
    "1-hexene": "#4a3aa7", "R152a": "#e34948",
}
FLUID_MARKERS = {"cyclopentane": "o", "neopentane": "s", "n-octane": "^", "1-hexene": "D", "R152a": "v"}


def load():
    rows = [r for r in csv.DictReader(open(RESULTS_CSV)) if r["branch"] == "liquid"]
    P_exp = np.array([float(r["P_exp"]) for r in rows])
    P_hat = np.array([float(r["P_ensemble_mean"]) for r in rows])
    fluid = np.array([r["fluid"] for r in rows])
    return P_exp, P_hat, fluid


def alt_a_hexbin(P_exp, P_hat, fluid):
    """Density-colored hexbin parity plot: shows WHERE points cluster
    relative to the diagonal, without per-fluid color competing for
    attention - a different read than the categorical version."""
    fig, ax = plt.subplots(figsize=(6.5, 6.0), dpi=600)
    lims = [min(P_exp.min(), P_hat[P_hat > 0].min()) * 0.5, max(P_exp.max(), P_hat.max()) * 2]
    logP_exp, logP_hat = np.log10(P_exp), np.log10(np.clip(P_hat, 1.0, None))
    hb = ax.hexbin(logP_exp, logP_hat, gridsize=32, cmap="Blues", mincnt=1)
    ax.plot(np.log10(lims), np.log10(lims), color="0.3", linewidth=1.2, linestyle="--", zorder=3)
    ax.set_xlabel(r"$\log_{10}$ Experimental pressure (Pa)", fontsize=14)
    ax.set_ylabel(r"$\log_{10}$ Ensemble-mean predicted pressure (Pa)", fontsize=14)
    ax.tick_params(labelsize=12)
    cbar = fig.colorbar(hb, ax=ax)
    cbar.set_label("Number of points", fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_alt_A_hexbin_density.png")
    plt.close(fig)


def alt_b_error_vs_pressure(P_exp, P_hat, fluid):
    """Relative error directly on the y-axis versus experimental pressure
    on the x-axis, rather than a log-log parity plot - removes the need
    to visually judge distance from a diagonal, arguably more direct for
    reading OFF the actual accuracy at a glance."""
    rel_err = np.abs(P_hat - P_exp) / P_exp * 100
    fig, ax = plt.subplots(figsize=(7.0, 5.2), dpi=600)
    for fl in FLUID_COLORS:
        mask = fluid == fl
        if mask.sum() == 0:
            continue
        ax.scatter(P_exp[mask], np.clip(rel_err[mask], 1e-6, None), s=24, alpha=0.7,
                   color=FLUID_COLORS[fl], marker=FLUID_MARKERS[fl], label=f"{fl} ($n$={mask.sum()})")
    ax.axhline(5, color="0.3", linewidth=1.1, linestyle="--", label="5% threshold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Experimental pressure (Pa)", fontsize=14)
    ax.set_ylabel("Absolute relative pressure error (%)", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=9.5, loc="upper left", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_alt_B_error_vs_pressure.png")
    plt.close(fig)


def alt_c_small_multiples(P_exp, P_hat, fluid):
    """Same parity data as the main figure, but faceted into one small
    panel per fluid instead of overlaying all five with color - removes
    any risk of overlapping markers hiding a fluid's own pattern."""
    fluids = list(FLUID_COLORS.keys())
    fig, axes = plt.subplots(1, 5, figsize=(19.0, 4.2), dpi=600, sharex=True, sharey=True)
    lims = [min(P_exp.min(), P_hat[P_hat > 0].min()) * 0.5, max(P_exp.max(), P_hat.max()) * 2]
    for ax, fl in zip(axes, fluids):
        mask = fluid == fl
        ax.plot(lims, lims, color="0.3", linewidth=1, linestyle="--", zorder=1)
        ax.scatter(P_exp[mask], np.clip(P_hat[mask], 1.0, None), s=20, alpha=0.75,
                   color=FLUID_COLORS[fl], marker=FLUID_MARKERS[fl], zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(f"{fl} ($n$={mask.sum()})", fontsize=12.5)
        ax.tick_params(labelsize=10)
        ax.grid(True, which="major", linestyle="-", linewidth=0.5, color="0.88")
        ax.set_axisbelow(True)
        ax.set_aspect("equal")
    axes[0].set_ylabel("Predicted pressure (Pa)", fontsize=13)
    fig.supxlabel("Experimental pressure (Pa)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_alt_C_small_multiples.png")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    P_exp, P_hat, fluid = load()
    alt_a_hexbin(P_exp, P_hat, fluid)
    alt_b_error_vs_pressure(P_exp, P_hat, fluid)
    alt_c_small_multiples(P_exp, P_hat, fluid)
    print(f"wrote 3 alternatives to {OUT_DIR}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
