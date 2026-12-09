"""
FPE round 2 graphical abstract (replaces the round-1 version, which showed
results from the withdrawn pressure-targeted protocol). Left: model pipeline.
Right: genuine bubble-point flash, warm start, 201 held-out test points,
GNN-PINN ensemble vs Peng-Robinson with fitted k_ij (same algorithm).
Output: 07-submission/graphical-abstract.{png,pdf}, 2700 x 1080 px at 300 dpi.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "03-computation" / "results"
OUT = ROOT / "07-submission"
INK = "#262626"


def main() -> int:
    m = pd.read_csv(RES / "real_flash_heldout.csv")
    c = pd.read_csv(RES / "classical_flash_reference.csv")
    m = m[m.condition == "warm"].rename(columns={"P_flash_pred": "P_pred", "P_rel_err": "rel_err"})
    pr = c[(c.model == "PR_kijfit") & (c.condition == "warm")]
    assert len(m) == 201 and len(pr) == 201

    plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig = plt.figure(figsize=(9.0, 3.6))
    # --- left: pipeline boxes ---
    axl = fig.add_axes([0.0, 0.0, 0.36, 1.0]); axl.axis("off"); axl.set_xlim(0, 1); axl.set_ylim(0, 1)
    steps = ["Molecular graph\n(H, C, F, Cl)", "GNN encoder +\nmixing layer",
             r"Residual Helmholtz" "\n" r"network $a^{\mathrm{res}}$",
             r"Autograd: $P$, $Z$, $\ln\phi_i$" "\n(Maxwell-consistent)"]
    ys = [0.86, 0.62, 0.38, 0.14]
    for i, (t, y) in enumerate(zip(steps, ys)):
        axl.add_patch(FancyBboxPatch((0.08, y - 0.085), 0.84, 0.17, boxstyle="round,pad=0.01,rounding_size=0.03",
                                     fc="#f3f3f3", ec=INK, lw=1.0))
        axl.text(0.5, y, t, ha="center", va="center", fontsize=11)
        if i < 3:
            axl.annotate("", xy=(0.5, ys[i + 1] + 0.09), xytext=(0.5, y - 0.09),
                         arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    # --- right: two parity panels ---
    lims = [10, 1e7]
    for k, (title, d, col) in enumerate([("GNN-PINN ensemble", m, "#e34948"),
                                         (r"Peng--Robinson, fitted $k_{ij}$".replace("--", "-"), pr, "#2a78d6")]):
        ax = fig.add_axes([0.42 + k * 0.29, 0.17, 0.25, 0.66])
        ax.plot(lims, lims, color="0.55", lw=1, ls="--")
        ax.scatter(d.P_exp, np.clip(d.P_pred, *lims), s=10, color=col, alpha=0.7, edgecolors="none")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect("equal")
        ax.set_xticks([1e2, 1e4, 1e6]); ax.set_yticks([1e2, 1e4, 1e6])
        ax.tick_params(labelsize=10)
        ax.set_xlabel("Experimental P (Pa)", fontsize=11)
        if k == 0:
            ax.set_ylabel("Flash-solved P (Pa)", fontsize=11)
        med = 100 * d.rel_err.median()
        ax.set_title(f"{title}\nmedian error {med:.1f}%", fontsize=11.5)
    fig.text(0.705, 0.955, "Genuine bubble-point flash, 201 held-out points", ha="center", fontsize=11.5,
             weight="bold")
    fig.savefig(OUT / "graphical-abstract.png", dpi=300)
    fig.savefig(OUT / "graphical-abstract.pdf")
    print("wrote", OUT / "graphical-abstract.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
