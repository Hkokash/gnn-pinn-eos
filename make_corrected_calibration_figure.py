"""
FPE round-1 review response (Reviewer 2 M5(f)): corrected version of
calibration_scatter.pdf, built from real_flash_heldout.csv's genuine
(non-circular) flash results. The original figure's "reliable error
indicator" framing is no longer asserted without qualification (see
results.tex) - this figure reports the same correlation honestly, on
the corrected data, without the stronger claim.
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


def main() -> int:
    rows = [r for r in csv.DictReader(open(RESULTS_CSV)) if r["condition"] == "warm"]
    std_norm = np.array([float(r["P_flash_std"]) for r in rows]) / np.array([float(r["P_exp"]) for r in rows])
    rel_err = np.array([float(r["P_rel_err"]) for r in rows])

    valid = np.isfinite(std_norm) & np.isfinite(rel_err) & (std_norm > 0) & (rel_err > 0)
    std_v, err_v = std_norm[valid], rel_err[valid]
    corr = np.corrcoef(np.log10(std_v), np.log10(err_v))[0, 1]

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(std_v, err_v, s=18, alpha=0.5, color="#2a78d6")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Ensemble std. of flash-solved pressure / $P_{exp}$", fontsize=10.5)
    ax.set_ylabel("Absolute relative pressure error", fontsize=10.5)
    ax.set_title(f"Pearson correlation (log-log) = {corr:.3f}, $n$={valid.sum()}\n"
                 f"(warm-start condition, genuine flash solve)", fontsize=10)
    ax.grid(True, which="major", linestyle="-", linewidth=0.5, color="0.88")
    ax.set_axisbelow(True)
    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "corrected_calibration_scatter.pdf")
    fig.savefig(OUT_DIR / "corrected_calibration_scatter.png", dpi=150)
    print(f"wrote {OUT_DIR / 'corrected_calibration_scatter.pdf'}  corr={corr:.4f}  n={valid.sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
