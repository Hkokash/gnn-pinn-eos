"""
Manuscript rework: per-held-out-fluid isofugacity residual bar chart.

Reads directly from 03-computation/results/per_fluid_generalization.csv
(the same source as tables/per_fluid_generalization.tex) - no numbers
are re-derived or estimated. Provides a visual complement to Table 1
so the mean/median divergence discussed in the text (a small number of
outlier points dominating the mean for some fluids) is directly visible
rather than only tabulated.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "per_fluid_generalization.csv"
OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"

COLOR_MEAN = "#2a78d6"
COLOR_MEDIAN = "#eda100"
FLOOR = 1e-16  # log-scale floor for zero/near-zero residuals


def main() -> int:
    with open(RESULTS_CSV) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: float(r["isofugacity_residual_mean"]), reverse=True)

    names = [r["held_out_fluid"] for r in rows]
    means = np.array([max(float(r["isofugacity_residual_mean"]), FLOOR) for r in rows])
    medians = np.array([max(float(r["isofugacity_residual_median"]), FLOOR) for r in rows])
    n_points = [int(r["n_points"]) for r in rows]

    y = np.arange(len(names))
    height = 0.35

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=600)
    ax.barh(y + height / 2, means, height=height, color=COLOR_MEAN, label="Mean residual")
    ax.barh(y - height / 2, medians, height=height, color=COLOR_MEDIAN, label="Median residual")
    ax.set_xscale("log")
    ax.set_xlim(1e-16, 10)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n} ($n$={p})" for n, p in zip(names, n_points)], fontsize=12)
    ax.set_xlabel("Isofugacity residual (Huber, dimensionless)", fontsize=14)
    ax.tick_params(axis="x", labelsize=12)
    ax.grid(True, which="major", axis="x", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=11, loc="lower right", frameon=False)
    ax.invert_yaxis()

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "per_fluid_bar.pdf"
    out_png = OUT_DIR / "per_fluid_bar.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png)
    print(f"wrote {out_pdf} and {out_png}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
