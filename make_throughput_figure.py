"""
Milestone 5: throughput scaling figure for the manuscript (Section 4.4).

Plots GNN-PINN (single model), the K=5 ensemble, and the classical
k_ij-ANN+PR baseline's points/sec vs batch size (log-log), reading
directly from the real, already-verified benchmark_throughput.csv - no
numbers are re-derived or estimated here.

Per the PI's explicit directive: the M=100,000 single-model collapse
(19.2GB peak vs the 8GB RTX 5060) is shown, not hidden or cropped, with
an analytical annotation explaining it as a VRAM-paging boundary. The
chunked ensemble points (M=10,000 and M=100,000, measured via real
sequential batch-size chunking - see benchmark_throughput.py's
_time_it_chunked) are marked with a hollow marker style to visually
distinguish "genuinely measured via chunking" from "measured as one
single vectorized batch," since the two regimes have different
overhead characteristics and conflating them would be misleading.

Colors from the dataviz skill's validated categorical palette (fixed
slot order, CVD-safe): slot 1 (blue) = GNN-PINN single, slot 6 (red) =
classical baseline, slot 4 (green) = K=5 ensemble.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "benchmark_throughput.csv"
OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"

COLOR_GNN_PINN = "#2a78d6"   # categorical slot 1 (blue)
COLOR_CLASSICAL = "#e34948"  # categorical slot 6 (red)
COLOR_ENSEMBLE = "#008300"   # categorical slot 4 (green)


def load_rows() -> list[dict]:
    with open(RESULTS_CSV) as f:
        reader = csv.DictReader(f)
        return list(reader)


def main() -> int:
    rows = load_rows()
    M = [int(r["batch_size"]) for r in rows]
    gnn_pinn = [float(r["gnn_pinn_pts_per_sec"]) for r in rows]
    classical = [float(r["classical_pts_per_sec"]) for r in rows]
    gnn_pinn_mem = [float(r["gnn_pinn_peak_mem_gb"]) for r in rows]

    ens_M, ens_pts, ens_chunked = [], [], []
    for r in rows:
        if r.get("ensemble_k5_pts_per_sec"):
            ens_M.append(int(r["batch_size"]))
            ens_pts.append(float(r["ensemble_k5_pts_per_sec"]))
            ens_chunked.append(r.get("ensemble_k5_chunked") == "True")

    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=600)

    ax.plot(M, classical, marker="s", color=COLOR_CLASSICAL, linewidth=2, markersize=6,
             label="Classical ($k_{ij}$-ANN + PR, Cardano)")
    ax.plot(M, gnn_pinn, marker="o", color=COLOR_GNN_PINN, linewidth=2, markersize=6,
             label="GNN-PINN (single model)")

    # Ensemble: solid segment for non-chunked points, hollow markers + dashed
    # segment for chunked points, so the two measurement regimes are visually
    # distinct rather than implying one continuous, uniformly-measured curve.
    solid_M = [m for m, c in zip(ens_M, ens_chunked) if not c]
    solid_pts = [p for p, c in zip(ens_pts, ens_chunked) if not c]
    chunk_M = [m for m, c in zip(ens_M, ens_chunked) if c]
    chunk_pts = [p for p, c in zip(ens_pts, ens_chunked) if c]
    ax.plot(solid_M, solid_pts, marker="^", color=COLOR_ENSEMBLE, linewidth=2, markersize=6,
             label="GNN-PINN Ensemble ($K$=5)")
    if solid_M and chunk_M:
        ax.plot([solid_M[-1]] + chunk_M, [solid_pts[-1]] + chunk_pts, marker="^",
                 color=COLOR_ENSEMBLE, linewidth=2, markersize=8, linestyle="--",
                 markerfacecolor="white", markeredgecolor=COLOR_ENSEMBLE, markeredgewidth=1.5)

    # --- memory-paging boundary annotation at M=100,000 (single model) ---
    # No specific hardware capacity figures shown here or in the caption -
    # the qualitative mechanism (required memory exceeds what's available,
    # forcing a fallback to slower paged memory) is the load-bearing point,
    # not the exact GB numbers of the particular evaluation GPU used.
    idx_100k = M.index(100_000) if 100_000 in M else None
    if idx_100k is not None:
        ax.annotate(
            f"memory-paging boundary\n"
            f"({gnn_pinn[M.index(10_000)]:,.0f} → {gnn_pinn[idx_100k]:,.0f} pts/s)",
            xy=(100_000, gnn_pinn[idx_100k]), xytext=(6_000, gnn_pinn[idx_100k] * 0.12),
            fontsize=10, color=COLOR_GNN_PINN, ha="left",
            arrowprops=dict(arrowstyle="->", color=COLOR_GNN_PINN, lw=1.2),
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Batch size $M$ (points)", fontsize=14)
    ax.set_ylabel("Throughput (points/second)", fontsize=14)
    ax.set_title("GPU Batch Throughput Scaling", fontsize=13.5)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10.5, loc="upper left", frameon=False)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "throughput_scaling.pdf"
    fig.savefig(out_path)
    out_path_png = OUT_DIR / "throughput_scaling.png"
    fig.savefig(out_path_png)
    print(f"wrote {out_path} and {out_path_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
