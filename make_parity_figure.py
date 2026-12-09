"""
Milestone 6 (manuscript rework): parity plot (predicted vs experimental
bubble pressure) across the full real 900-point experimental set,
colored by held-out compound. Complements Table 1 (aggregate per-fluid
isofugacity residual) with a direct visual accuracy check on the
physical quantity (pressure) rather than only the internal-consistency
residual - the two can diverge (see the P-x-y figure and Results
Section discussion: a system can show excellent isofugacity
self-consistency while still being biased on absolute pressure).

REDESIGNED (2026-07-19, user feedback, third pass on this figure family):
the previous design used two separate figures - a main parity plot
(this one) and a second figure (pressure_tier_parity.pdf) showing the
same data stratified by pressure tercile. The user asked for these to
be merged into ONE figure: the main parity plot on top (unchanged from
before), with three zoomed per-tercile sub-panels below it, each
connected back to its corresponding region on the main plot by a
zoom-box (a rectangle drawn on the main plot plus connector lines to
the sub-panel), the same "zoom inset" convention used in many
publication figures. The three sub-panels reuse the earlier per-panel
independently-scaled axis design (each zoomed to that tercile's own
real data range, not a shared range) rather than the flawed original
version that shared axis limits across all three. This single script
now produces what were previously two figures (this file replaces both
parity_plot.pdf's old content and pressure_tier_parity.pdf, which is no
longer generated or referenced).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import LogLocator, NullFormatter
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"
STRAT_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "pressure_stratification.csv"

# Fixed categorical color order (dataviz skill palette), one slot per
# held-out fluid with real experimental data (5 - see Table 1).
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
ZOOM_BOX_COLOR = "0.35"


def load_data():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = ExperimentalVLEDataset()
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_experimental)
    ensemble = EnsembleNeuralEoS().to(device)

    fluid_all, P_exp_all, P_hat_all = [], [], []
    idx = 0
    for batch in loader:
        bsz = batch["x"].shape[0]
        fluid_all.append(dataset.fluid_1[idx: idx + bsz])
        idx += bsz

        T_r_L = batch["T_r_L"].to(device)
        T_c_mix_x = batch["T_c_mix_x"].to(device)
        v_c_mix_x = batch["v_c_mix_x"].to(device)
        P_exp = batch["P_exp"].to(device)
        x = batch["x"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)

        out_L = ensemble.forward_at_experimental_point(T_r_L, P_exp, x, g1, g2, T_c_mix_x, v_c_mix_x)
        P_exp_all.append(P_exp.squeeze(1).detach().cpu().numpy())
        P_hat_all.append(out_L["P_mean"].squeeze(1).detach().cpu().numpy())

    return np.concatenate(fluid_all), np.concatenate(P_exp_all), np.concatenate(P_hat_all)


def main() -> int:
    fluid_arr, P_exp_arr, P_hat_arr = load_data()
    P_hat_clip = np.clip(P_hat_arr, 1.0, None)

    strat = list(csv.DictReader(open(STRAT_CSV)))
    bounds = {r["tier"]: (float(r["P_min_Pa"]), float(r["P_max_Pa"])) for r in strat}
    t1, t2 = np.log10(bounds["low"][1]), np.log10(bounds["mid"][1])
    logP = np.log10(P_exp_arr)
    tier_of_point = np.where(logP < t1, "low", np.where(logP < t2, "mid", "high"))

    fig = plt.figure(figsize=(11.5, 13.5), dpi=600)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.32, wspace=0.28)
    ax_top = fig.add_subplot(gs[0, :])

    top_lims = [min(P_exp_arr.min(), P_hat_clip.min()) * 0.5, max(P_exp_arr.max(), P_hat_clip.max()) * 2]
    ax_top.plot(top_lims, top_lims, color="gray", linewidth=1, linestyle="--", zorder=1, label="Exact agreement")
    for fl in FLUID_COLORS:
        mask = fluid_arr == fl
        if mask.sum() == 0:
            continue
        ax_top.scatter(P_exp_arr[mask], P_hat_clip[mask], s=22, alpha=0.7, color=FLUID_COLORS[fl],
                       marker=FLUID_MARKERS[fl], label=f"{fl} ($n$={mask.sum()})", zorder=2)
    ax_top.set_xscale("log")
    ax_top.set_yscale("log")
    ax_top.set_xlim(top_lims)
    ax_top.set_ylim(top_lims)
    ax_top.set_xlabel("Experimental pressure (Pa)", fontsize=14)
    ax_top.set_ylabel("Ensemble-mean predicted pressure (Pa)", fontsize=14)
    ax_top.tick_params(axis="both", labelsize=12)
    ax_top.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax_top.set_axisbelow(True)
    ax_top.legend(fontsize=9.5, loc="lower right", frameon=False)
    ax_top.set_aspect("equal")

    bottom_axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
    for ax, tname in zip(bottom_axes, ["low", "mid", "high"]):
        m_tier = tier_of_point == tname
        P_exp_t, P_hat_t = P_exp_arr[m_tier], P_hat_clip[m_tier]
        lo = min(P_exp_t.min(), P_hat_t.min()) / 1.8
        hi = max(P_exp_t.max(), P_hat_t.max()) * 1.8
        lims = [lo, hi]

        ax.plot(lims, lims, color="gray", linewidth=1, linestyle="--", zorder=1)
        for fl in FLUID_COLORS:
            mask = m_tier & (fluid_arr == fl)
            if mask.sum() == 0:
                continue
            ax.scatter(P_exp_arr[mask], P_hat_clip[mask], s=24, alpha=0.75, color=FLUID_COLORS[fl],
                       marker=FLUID_MARKERS[fl], zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, numticks=5))
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Experimental pressure (Pa)", fontsize=12.5)
        if tname == "low":
            ax.set_ylabel("Predicted pressure (Pa)", fontsize=12.5)
        ax.tick_params(axis="both", labelsize=10.5)
        ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
        ax.set_axisbelow(True)
        ax.set_aspect("equal")

        # --- zoom-box on the main plot + connector lines to this sub-panel ---
        rect = Rectangle((lims[0], lims[0]), lims[1] - lims[0], lims[1] - lims[0],
                          fill=False, edgecolor=ZOOM_BOX_COLOR, linewidth=1.3, zorder=4)
        ax_top.add_patch(rect)
        for corner_top, corner_bottom in [((lims[0], lims[0]), (0, 1)), ((lims[1], lims[0]), (1, 1))]:
            con = ConnectionPatch(xyA=corner_top, coordsA=ax_top.transData,
                                   xyB=corner_bottom, coordsB=ax.transAxes,
                                   color=ZOOM_BOX_COLOR, linewidth=0.9, linestyle=":", zorder=0)
            fig.add_artist(con)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "parity_plot.pdf"
    out_png = OUT_DIR / "parity_plot.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png)
    print(f"wrote {out_pdf} and {out_png}", file=sys.stderr)

    rel_err = np.abs(P_hat_arr - P_exp_arr) / P_exp_arr
    print(f"[parity] median relative error: {np.median(rel_err)*100:.2f}%  "
          f"mean: {np.mean(rel_err)*100:.2f}%", file=sys.stderr)
    for fl in FLUID_COLORS:
        mask = fluid_arr == fl
        if mask.sum() == 0:
            continue
        print(f"[parity]   {fl}: median rel. error = {np.median(rel_err[mask])*100:.2f}%", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
