"""
Manuscript rework: near-critical robustness bar chart.

Reads directly from 03-computation/results/benchmark_convergence.csv
(5 trials, 2000 points/trial, synthetic stress-test batch concentrated
at T_r in [0.9, 1.1]) - the same source as the near-critical columns of
tables/performance_comparison.tex. Plots, for each of the three
methods, the unphysical-prediction rate and the rate of remaining
(physically well-formed) predictions whose corrected pressure still
misses the target by more than 5%, as mean +/- standard deviation
across the 5 trials.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "benchmark_convergence.csv"
OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"

COLOR_UNPHYS = "#e34948"
COLOR_MISS5 = "#2a78d6"


def main() -> int:
    with open(RESULTS_CSV) as f:
        rows = list(csv.DictReader(f))

    classical_unphys = np.array([float(r["classical_rate_unphysical"]) for r in rows]) * 100
    single_unphys = np.array([float(r["gnn_pinn_rate_unphysical"]) for r in rows]) * 100
    ensemble_unphys = np.array([float(r["ensemble_mean_rate_unphysical"]) for r in rows]) * 100

    single_miss5 = np.array([float(r["gnn_pinn_rate_residual_exceeds_5pct"]) for r in rows]) * 100
    ensemble_miss5 = np.array([float(r["ensemble_mean_rate_residual_exceeds_5pct"]) for r in rows]) * 100

    methods = ["Classical\n($k_{ij}$-ANN + PR)", "GNN-PINN\n(single)", "GNN-PINN\nEnsemble ($K$=5)"]
    unphys_mean = [classical_unphys.mean(), single_unphys.mean(), ensemble_unphys.mean()]
    unphys_std = [classical_unphys.std(), single_unphys.std(), ensemble_unphys.std()]
    # Not applicable to the classical baseline (exact by construction at its own root).
    miss5_mean = [np.nan, single_miss5.mean(), ensemble_miss5.mean()]
    miss5_std = [np.nan, single_miss5.std(), ensemble_miss5.std()]

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=600)
    ax.bar(x - width / 2, unphys_mean, width, yerr=unphys_std, capsize=3,
           color=COLOR_UNPHYS, label="Unphysical-prediction rate")
    ax.bar(x + width / 2, miss5_mean, width, yerr=miss5_std, capsize=3,
           color=COLOR_MISS5, label="Residual $>$5\\% (of well-formed predictions)")

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylabel("Rate (\\%)", fontsize=14)
    ax.tick_params(axis="y", labelsize=12)
    # Y-axis scaled to the real data range (with headroom), not a fixed
    # 0-100% - the real values here never exceed ~20%, so a 0-100 axis
    # (appropriate for a rate that COULD span the full range) wasted most
    # of the plot area and made every bar look tiny.
    y_max = max(u + s for u, s in zip(unphys_mean, unphys_std))
    y_max = max(y_max, max(m + s for m, s in zip(miss5_mean, miss5_std) if not np.isnan(m)))
    ax.set_ylim(0, y_max * 1.25)
    ax.grid(True, which="major", axis="y", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, loc="upper left", frameon=False)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "robustness_bar.pdf"
    out_png = OUT_DIR / "robustness_bar.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png)
    print(f"wrote {out_pdf} and {out_png}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
