"""
FPE round-1 review response: the genuine (non-circular) parity plot,
built from real_flash_heldout.csv - the actual bubble-point flash
solver's output (P_exp never given to the solver, only used afterward to
score it), not the old Newton-residual-against-P_exp evaluation that
produced the original parity_plot.pdf. Reports the warm-start condition
(the headline number used throughout the revised manuscript) with the
cold-start condition shown as a second panel for direct, honest
comparison - the whole point of this figure is to show both, not just
the better-looking one.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "real_flash_heldout.csv"
OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"

FLUID_COLORS = {
    "cyclopentane": "#2a78d6",
    "neopentane": "#1baf7a",
    "n-octane": "#eda100",
    "1-hexene": "#4a3aa7",
    "R152a": "#e34948",
}
FLUID_MARKERS = {"cyclopentane": "o", "neopentane": "s", "n-octane": "^", "1-hexene": "D", "R152a": "v"}


def main() -> int:
    rows = list(csv.DictReader(open(RESULTS_CSV)))
    warm = [r for r in rows if r["condition"] == "warm"]
    cold = [r for r in rows if r["condition"] == "cold"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    lims = [1, 1e7]

    for ax, data, title in zip(axes, (warm, cold), ("Warm start ($P_{init}=P_{exp}$)", "Cold start ($P_{init}=$1 atm)")):
        ax.plot(lims, lims, color="gray", linewidth=1, linestyle="--", zorder=1, label="Exact agreement")
        fluid_arr = np.array([r["fluid"] for r in data])
        P_exp = np.array([float(r["P_exp"]) for r in data])
        P_pred = np.clip(np.array([float(r["P_flash_pred"]) for r in data]), 1.0, None)
        for fl in FLUID_COLORS:
            mask = fluid_arr == fl
            if mask.sum() == 0:
                continue
            ax.scatter(P_exp[mask], P_pred[mask], s=20, alpha=0.7, color=FLUID_COLORS[fl],
                       marker=FLUID_MARKERS[fl], label=f"{fl} ($n$={mask.sum()})", zorder=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_aspect("equal")
        ax.set_xlabel("Experimental pressure (Pa)", fontsize=11)
        ax.set_ylabel("Flash-solved pressure (Pa)", fontsize=11)
        rel_err = np.array([float(r["P_rel_err"]) for r in data])
        median_err = np.median(rel_err) * 100
        within5 = np.mean(rel_err < 0.05) * 100
        ax.set_title(f"{title}\nmedian error {median_err:.1f}%, {within5:.1f}% within 5%", fontsize=11)
        ax.tick_params(labelsize=9)
        ax.grid(True, which="major", linestyle="-", linewidth=0.5, color="0.88")
        ax.set_axisbelow(True)

    axes[0].legend(fontsize=7.5, loc="lower right", frameon=False)
    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "corrected_parity_plot.pdf")
    fig.savefig(OUT_DIR / "corrected_parity_plot.png", dpi=150)
    print(f"wrote {OUT_DIR / 'corrected_parity_plot.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
