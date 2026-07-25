"""
User-requested (2026-07-19): 2-3 alternative representations of the
calibration scatter figure (Figure 9, calibration_scatter.pdf), saved
OUTSIDE the manuscript (06-review/figure-alternatives/) for the user to
compare and choose from. Reuses the same real per-point data
(diagnostic_per_point.csv) as make_diagnostic_figures.py.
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
    rows = list(csv.DictReader(open(RESULTS_CSV)))
    P_std_frac = np.array([float(r["P_ensemble_std"]) / float(r["P_exp"]) if float(r["P_exp"]) != 0
                            else np.nan for r in rows])
    rel_err = np.array([float(r["abs_rel_pressure_error"]) for r in rows])
    fluid = np.array([r["fluid"] for r in rows])
    finite = np.isfinite(P_std_frac) & np.isfinite(rel_err) & (P_std_frac > 0) & (rel_err > 0)
    return P_std_frac[finite], rel_err[finite], fluid[finite]


def alt_a_by_fluid(P_std_frac, rel_err, fluid):
    """Same scatter, colored by held-out fluid instead of a single flat
    color - tests whether the strong error/disagreement correlation
    holds uniformly across fluids or is driven by one of them."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=600)
    for fl in FLUID_COLORS:
        mask = fluid == fl
        if mask.sum() == 0:
            continue
        ax.scatter(P_std_frac[mask], rel_err[mask], s=16, alpha=0.55, color=FLUID_COLORS[fl],
                   marker=FLUID_MARKERS[fl], label=f"{fl}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Ensemble std. of predicted pressure / experimental pressure", fontsize=13)
    ax.set_ylabel("Absolute relative pressure error", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig9_alt_A_colored_by_fluid.png")
    plt.close(fig)


def alt_b_hexbin(P_std_frac, rel_err, fluid):
    """Density-colored hexbin version - with 1800 overlapping points on
    the original scatter, a density view can make the correlation trend
    easier to read than semi-transparent markers alone."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=600)
    hb = ax.hexbin(np.log10(P_std_frac), np.log10(rel_err), gridsize=30, cmap="Blues", mincnt=1)
    ax.set_xlabel(r"$\log_{10}$(Ensemble std. / experimental pressure)", fontsize=13)
    ax.set_ylabel(r"$\log_{10}$(Absolute relative pressure error)", fontsize=13)
    ax.tick_params(labelsize=12)
    cbar = fig.colorbar(hb, ax=ax)
    cbar.set_label("Number of points", fontsize=12)
    cbar.ax.tick_params(labelsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig9_alt_B_hexbin_density.png")
    plt.close(fig)


def alt_c_binned_trend(P_std_frac, rel_err, fluid):
    """Binned-median trend line with interquartile shading instead of a
    raw scatter - directly shows the monotonic relationship between
    disagreement and error as a single clear curve."""
    log_std = np.log10(P_std_frac)
    bins = np.linspace(log_std.min(), log_std.max(), 16)
    bin_idx = np.digitize(log_std, bins)
    centers, medians, q25, q75, counts = [], [], [], [], []
    for i in range(1, len(bins)):
        m = bin_idx == i
        if m.sum() < 5:
            continue
        centers.append(10 ** ((bins[i - 1] + bins[i]) / 2))
        vals = rel_err[m]
        medians.append(np.median(vals))
        q25.append(np.percentile(vals, 25))
        q75.append(np.percentile(vals, 75))
        counts.append(m.sum())

    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=600)
    ax.scatter(P_std_frac, rel_err, s=8, alpha=0.12, color="0.6", zorder=1)
    ax.fill_between(centers, q25, q75, color="#2a78d6", alpha=0.25, zorder=2, label="Interquartile range")
    ax.plot(centers, medians, color="#2a78d6", marker="o", markersize=5, linewidth=2, zorder=3,
            label="Median (binned)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Ensemble std. of predicted pressure / experimental pressure", fontsize=13)
    ax.set_ylabel("Absolute relative pressure error", fontsize=14)
    ax.tick_params(labelsize=12)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10.5, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig9_alt_C_binned_trend.png")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    P_std_frac, rel_err, fluid = load()
    alt_a_by_fluid(P_std_frac, rel_err, fluid)
    alt_b_hexbin(P_std_frac, rel_err, fluid)
    alt_c_binned_trend(P_std_frac, rel_err, fluid)
    print(f"wrote 3 alternatives to {OUT_DIR}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
