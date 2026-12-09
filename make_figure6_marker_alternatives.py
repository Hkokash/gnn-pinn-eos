"""
User-requested (2026-07-19): Figure 6 (parity_plot.pdf) itself is being
kept as the manuscript's main figure - the user rejected the earlier
alternative REPRESENTATIONS (hexbin/error-vs-pressure/small-multiples).
This script instead tests different MARKER STYLES only (same layout,
same colors, same data) to see if dense, overlapping clusters read more
clearly - saved OUTSIDE the manuscript for comparison, not auto-adopted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[2] / "06-review" / "figure-alternatives"

FLUID_COLORS = {
    "cyclopentane": "#2a78d6", "neopentane": "#1baf7a", "n-octane": "#eda100",
    "1-hexene": "#4a3aa7", "R152a": "#e34948",
}
FLUID_MARKERS = {"cyclopentane": "o", "neopentane": "s", "n-octane": "^", "1-hexene": "D", "R152a": "v"}


def load():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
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


def base_plot(P_exp, P_hat):
    fig, ax = plt.subplots(figsize=(6.0, 6.0), dpi=600)
    lims = [min(P_exp.min(), P_hat[P_hat > 0].min()) * 0.5, max(P_exp.max(), P_hat.max()) * 2]
    ax.plot(lims, lims, color="gray", linewidth=1, linestyle="--", zorder=1, label="Exact agreement")
    return fig, ax, lims


def alt_d_hollow_markers(fluid, P_exp, P_hat):
    """Unfilled (hollow) markers with colored edges only, instead of
    solid fills - overlapping points in dense clusters show as
    accumulated rings/edges rather than a single opaque blob, so density
    within a cluster stays visible instead of being hidden."""
    fig, ax, lims = base_plot(P_exp, P_hat)
    for fl in FLUID_COLORS:
        mask = fluid == fl
        if mask.sum() == 0:
            continue
        ax.scatter(P_exp[mask], np.clip(P_hat[mask], 1.0, None), s=32, facecolors="none",
                   edgecolors=FLUID_COLORS[fl], linewidths=1.1, marker=FLUID_MARKERS[fl],
                   label=f"{fl} ($n$={mask.sum()})", zorder=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Experimental pressure (Pa)", fontsize=14)
    ax.set_ylabel("Ensemble-mean predicted pressure (Pa)", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, loc="upper left", frameon=False)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_alt_D_hollow_markers.png")
    plt.close(fig)


def alt_e_small_translucent(fluid, P_exp, P_hat):
    """Smaller, more translucent solid markers with no edge - dense
    overlapping regions darken naturally (more points stacked = more
    opaque) instead of any single point fully occluding the ones behind
    it, without changing marker shape identity."""
    fig, ax, lims = base_plot(P_exp, P_hat)
    for fl in FLUID_COLORS:
        mask = fluid == fl
        if mask.sum() == 0:
            continue
        ax.scatter(P_exp[mask], np.clip(P_hat[mask], 1.0, None), s=14, alpha=0.45,
                   color=FLUID_COLORS[fl], marker=FLUID_MARKERS[fl], linewidths=0,
                   label=f"{fl} ($n$={mask.sum()})", zorder=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Experimental pressure (Pa)", fontsize=14)
    ax.set_ylabel("Ensemble-mean predicted pressure (Pa)", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, loc="upper left", frameon=False, markerscale=1.8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig6_alt_E_small_translucent.png")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fluid, P_exp, P_hat = load()
    alt_d_hollow_markers(fluid, P_exp, P_hat)
    alt_e_small_translucent(fluid, P_exp, P_hat)
    print(f"wrote 2 marker alternatives to {OUT_DIR}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
