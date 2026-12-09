"""
FPE round-1 review response (Reviewer 2 M2): corrected version of
residual_histogram.pdf / per_fluid_bar.pdf, built from
isofugacity_root_check.csv. Flags, rather than hides, which points'
near-zero isofugacity residual is a same-root-collapse artifact (liquid
and vapor branch volumes agreeing to within 1e-6 relative) versus a
genuinely distinct two-phase evaluation - directly visualizing the
mechanism described in Section 4.3 instead of only stating it in prose.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "isofugacity_root_check.csv"
OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"

TRIVIAL_REL_TOL = 1e-6


def main() -> int:
    rows = list(csv.DictReader(open(CSV_PATH)))
    resid = np.array([float(r["isofugacity_residual_ensemble"]) for r in rows])
    v_r_L = np.array([float(r["v_r_L_ens_mean"]) for r in rows])
    v_r_V = np.array([float(r["v_r_V_ens_mean"]) for r in rows])
    rel_diff = np.abs(v_r_L - v_r_V) / np.minimum(v_r_L, v_r_V)
    trivial = rel_diff < TRIVIAL_REL_TOL
    resid_safe = np.clip(resid, 1e-300, None)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    bins = np.logspace(-16, 2, 60)
    ax.hist(resid_safe[trivial], bins=bins, color="#e34948", alpha=0.75,
            label=f"Same-root collapse (n={trivial.sum()}) - artifact, not accuracy")
    ax.hist(resid_safe[~trivial], bins=bins, color="#2a78d6", alpha=0.75,
            label=f"Genuinely distinct branches (n={(~trivial).sum()})")
    ax.set_xscale("log")
    ax.set_xlabel("Ensemble-mean isofugacity residual", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.axvline(1e-10, color="black", linestyle=":", linewidth=1, label="Original ``machine precision'' threshold")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    ax.set_title(f"{100*trivial.mean():.0f}% of all 201 held-out points' isofugacity residual\n"
                 f"reflects branch collapse, not phase-equilibrium accuracy", fontsize=10.5)
    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "corrected_residual_histogram.pdf")
    fig.savefig(OUT_DIR / "corrected_residual_histogram.png", dpi=150)
    print(f"wrote {OUT_DIR / 'corrected_residual_histogram.pdf'}  "
          f"({100*trivial.mean():.1f}% trivial overall)")

    # per-fluid breakdown
    fluids = sorted(set(r["fluid"] for r in rows))
    fluid_arr = np.array([r["fluid"] for r in rows])
    fig2, ax2 = plt.subplots(figsize=(7.5, 4.5))
    fracs = [100 * trivial[fluid_arr == fl].mean() for fl in fluids]
    ns = [int((fluid_arr == fl).sum()) for fl in fluids]
    bars = ax2.bar(fluids, fracs, color="#e34948", alpha=0.8)
    for b, n in zip(bars, ns):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"n={n}",
                  ha="center", fontsize=8.5)
    ax2.set_ylabel("% of points with branch collapse", fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="x", rotation=20, labelsize=9.5)
    plt.tight_layout()
    fig2.savefig(OUT_DIR / "corrected_per_fluid_collapse.pdf")
    fig2.savefig(OUT_DIR / "corrected_per_fluid_collapse.png", dpi=150)
    print(f"wrote {OUT_DIR / 'corrected_per_fluid_collapse.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
