"""
FPE round 2 (Reviewer 1: head-to-head with a classical flash). Three-panel
parity plot on the 201-point held-out test split, warm start, identical
bubble-point algorithm for all three: (a) K=5 GNN-PINN ensemble,
(b) Peng-Robinson with k_ij = 0, (c) Peng-Robinson with k_ij fitted per
binary pair on the train/validation pool only. Medians/within-5% are over
all 201 points (non-converged points scored at the pressure returned).
Inputs: real_flash_heldout.csv, classical_flash_reference.csv.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "03-computation" / "results"
OUT = ROOT / "05-manuscript" / "figures"

FLUID_COLORS = {"cyclopentane": "#2a78d6", "neopentane": "#1baf7a", "n-octane": "#eda100",
                "1-hexene": "#4a3aa7", "R152a": "#e34948"}
FLUID_MARKERS = {"cyclopentane": "o", "neopentane": "s", "n-octane": "^", "1-hexene": "D", "R152a": "v"}


def main() -> int:
    m = pd.read_csv(RES / "real_flash_heldout.csv")
    c = pd.read_csv(RES / "classical_flash_reference.csv")
    m = m[m.condition == "warm"].rename(columns={"P_flash_pred": "P_pred", "P_rel_err": "rel_err"})
    panels = [("(a) GNN-PINN ensemble ($K$=5)", m),
              ("(b) Peng-Robinson, $k_{ij}=0$", c[(c.model == "PR_kij0") & (c.condition == "warm")]),
              ("(c) Peng-Robinson, fitted $k_{ij}$", c[(c.model == "PR_kijfit") & (c.condition == "warm")])]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    lims = [10, 1e7]
    for ax, (title, d) in zip(axes, panels):
        assert len(d) == 201, (title, len(d))
        ax.plot(lims, lims, color="0.5", lw=1, ls="--", zorder=1)
        for fl, col in FLUID_COLORS.items():
            s = d[d.fluid == fl]
            ax.scatter(s.P_exp, np.clip(s.P_pred, lims[0], lims[1]), s=18, alpha=0.75, color=col,
                       marker=FLUID_MARKERS[fl], label=f"{fl} ($n$={len(s)})", zorder=2,
                       edgecolors="white", linewidths=0.3)
        med = 100 * d.rel_err.median()
        w5 = 100 * (d.rel_err <= 0.05).mean()
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
        ax.set_xlabel("Experimental pressure (Pa)")
        ax.set_title(f"{title}\nmedian {med:.1f}%, {w5:.1f}% within 5%", fontsize=10)
        ax.grid(True, which="major", lw=0.5, color="0.9"); ax.set_axisbelow(True)
    axes[0].set_ylabel("Flash-solved bubble pressure (Pa)")
    axes[0].legend(fontsize=7.5, loc="upper left", frameon=False)
    plt.tight_layout()
    fig.savefig(OUT / "flash_comparison_parity.pdf")
    fig.savefig(OUT / "flash_comparison_parity.png", dpi=200)
    print("wrote", OUT / "flash_comparison_parity.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
