"""
Milestone 6 (manuscript rework): the same 900-point parity data as Figure 6
(make_parity_figure.py), now visualized as a SINGLE combined parity plot
with the low/mid/high pressure terciles (bounds computed in
analyze_pressure_stratification.py, read back from pressure_stratification.csv)
marked on BOTH axes as shaded bands, creating a 3x3 grid over the full
data range. Same fluid color/marker key as make_parity_figure.py for
visual consistency across the two figures.

REDESIGNED (2026-07-19, user feedback, second pass): the first redesign
(three separate panels, each independently zoomed to its own tercile)
was itself found unsatisfying - "same thing, just cut data, three
panels." This version instead keeps ONE parity plot (not split into
separate panels) and divides the shared pressure range into low/mid/high
bands on both the x- and y-axis simultaneously, so the 9 resulting grid
cells directly show which combination of (true tercile, predicted
tercile) each point falls into - the 3 diagonal cells are "correct
regime," the 6 off-diagonal cells show cross-tercile mispredictions
directly, in one figure rather than three.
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
STRAT_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "pressure_stratification.csv"
OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"

FLUID_COLORS = {
    "cyclopentane": "#2a78d6",
    "neopentane": "#1baf7a",
    "n-octane": "#eda100",
    "1-hexene": "#4a3aa7",
    "R152a": "#e34948",
}
FLUID_MARKERS = {
    "cyclopentane": "o", "neopentane": "s", "n-octane": "^", "1-hexene": "D", "R152a": "v",
}

BAND_COLOR_DIAG = "#1baf7a"     # diagonal (correct-regime) cells
BAND_COLOR_OFFDIAG = "#e34948"  # off-diagonal (cross-regime) cells


def main() -> int:
    rows = [r for r in csv.DictReader(open(RESULTS_CSV)) if r["branch"] == "liquid"]
    P_exp = np.array([float(r["P_exp"]) for r in rows])
    P_hat = np.clip(np.array([float(r["P_ensemble_mean"]) for r in rows]), 1.0, None)
    fluid = np.array([r["fluid"] for r in rows])

    strat = list(csv.DictReader(open(STRAT_CSV)))
    bounds = {r["tier"]: (float(r["P_min_Pa"]), float(r["P_max_Pa"])) for r in strat}

    lims = [min(P_exp.min(), P_hat.min()) / 1.8, max(P_exp.max(), P_hat.max()) * 1.8]
    edges = [lims[0], bounds["low"][1], bounds["mid"][1], lims[1]]

    fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=600)

    # Shade the 9-cell grid: diagonal (correct-tercile) cells in a light
    # green tint, off-diagonal (cross-tercile mismatch) cells in a light
    # red tint - drawn first, behind the data and the diagonal line.
    for i in range(3):
        for j in range(3):
            color = BAND_COLOR_DIAG if i == j else BAND_COLOR_OFFDIAG
            ax.fill_betweenx([edges[j], edges[j + 1]], edges[i], edges[i + 1],
                              color=color, alpha=0.07, zorder=0, linewidth=0)
    for e in edges[1:-1]:
        ax.axvline(e, color="0.5", linewidth=0.8, linestyle=":", zorder=1)
        ax.axhline(e, color="0.5", linewidth=0.8, linestyle=":", zorder=1)

    ax.plot(lims, lims, color="0.3", linewidth=1.1, linestyle="--", zorder=2, label="Exact agreement")
    for fl in FLUID_COLORS:
        mask = fluid == fl
        if mask.sum() == 0:
            continue
        ax.scatter(P_exp[mask], P_hat[mask], s=24, alpha=0.75, color=FLUID_COLORS[fl],
                   marker=FLUID_MARKERS[fl], label=f"{fl} ($n$={mask.sum()})", zorder=3)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Experimental pressure (Pa)", fontsize=14)
    ax.set_ylabel("Ensemble-mean predicted pressure (Pa)", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, loc="upper left", frameon=False)
    ax.set_aspect("equal")

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "pressure_tier_parity.pdf"
    out_png = OUT_DIR / "pressure_tier_parity.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png)
    print(f"wrote {out_pdf} and {out_png}", file=sys.stderr)

    # Real cross-tabulation numbers for the caption/text - count how many
    # points fall in each (true tercile, predicted tercile) cell.
    def tier_of(vals):
        return np.where(vals < edges[1], 0, np.where(vals < edges[2], 1, 2))
    true_tier = tier_of(P_exp)
    pred_tier = tier_of(P_hat)
    n_diag = int(np.sum(true_tier == pred_tier))
    print(f"[pressure_tier] {n_diag}/{len(P_exp)} points ({n_diag/len(P_exp)*100:.1f}%) predicted "
          f"into the SAME pressure tercile as their true value", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
