"""
Manuscript rework: two diagnostic figures built from a fresh forward
pass of the trained single model and K=5 ensemble against the real
900-point experimental dataset (ExperimentalVLEDataset), reusing the
same evaluation pipeline as benchmark_pareto.py and
make_parity_figure.py rather than a second implementation of the
physics.

(a) Per-point isofugacity residual histogram (single model vs. ensemble
    mean), on a log-x axis, across all 900 points - a direct visual
    complement to Table 1's mean/median divergence discussion: makes
    the outlier-dominated distribution (most points near-exact, a
    minority far off) directly visible instead of only stated in
    aggregate.
(b) Ensemble epistemic standard deviation in predicted bubble pressure
    versus the absolute relative pressure error against experiment, one
    point per experimental measurement (liquid-branch and vapor-branch
    evaluations both included, 1800 points total) - tests directly
    whether higher inter-member disagreement is associated with larger
    absolute error, the same relationship inspected by hand for the
    R152a + n-butane system in the P-x-y figure, now checked across the
    full dataset.

Both panels are computed once in this script and cached to
03-computation/results/diagnostic_per_point.csv so the two figures and
any future reuse read the same real, already-computed numbers.
"""

from __future__ import annotations

import argparse
import csv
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
from flash_proxy import DirectVolumeProxy, solve_volume_nstep  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from losses import masked_isofugacity_loss  # noqa: E402
from train_stage1 import ModelBundle, MODELS_DIR  # noqa: E402

RESULTS_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "diagnostic_per_point.csv"
OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"

COLOR_SINGLE = "#e34948"
COLOR_ENSEMBLE = "#2a78d6"


def compute_per_point(device: str, ensemble_dir: Path | None = None) -> list[dict]:
    # DATA-LEAKAGE FIX (peer_review_report.md 2.1): evaluate only on the
    # fixed, held-out test split - see held_out_split.py.
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_experimental)

    model = ModelBundle().to(device).eval()
    proxy = DirectVolumeProxy().to(device).eval()
    ckpt = torch.load(MODELS_DIR / "stage2_finetune_best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    proxy.load_state_dict(ckpt["proxy"])

    ensemble = EnsembleNeuralEoS(ensemble_dir=ensemble_dir).to(device) if ensemble_dir is not None \
        else EnsembleNeuralEoS().to(device)

    rows = []
    idx = 0
    for batch in loader:
        bsz = batch["x"].shape[0]
        fluids = dataset.fluid_1[idx: idx + bsz]
        idx += bsz

        T_r_L = batch["T_r_L"].to(device); T_r_V = batch["T_r_V"].to(device)
        T_c_mix_x = batch["T_c_mix_x"].to(device); T_c_mix_y = batch["T_c_mix_y"].to(device)
        v_c_mix_x = batch["v_c_mix_x"].to(device); v_c_mix_y = batch["v_c_mix_y"].to(device)
        P_exp = batch["P_exp"].to(device)
        x = batch["x"].to(device); y = batch["y"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)

        # Single model (same one-step pipeline as benchmark_pareto.evaluate_gnn_pinn)
        h_1 = model.gnn(g1.x, g1.edge_index, g1.edge_attr, g1.batch)
        h_2 = model.gnn(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
        k_12 = model.gsml(h_1, h_2)
        log_P = torch.log(P_exp.clamp(min=1.0))
        v_r_L0, _ = proxy(T_r_L, log_P, x, h_1, h_2)
        _, v_r_V0 = proxy(T_r_V, log_P, y, h_1, h_2)
        v_r_L1 = solve_volume_nstep(model.eos, T_r_L, P_exp, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x, v_r_L0, n_steps=10)
        v_r_V1 = solve_volume_nstep(model.eos, T_r_V, P_exp, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y, v_r_V0, n_steps=10)
        out_L_single = model.eos.forward_properties(T_r_L, v_r_L1, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x)
        out_V_single = model.eos.forward_properties(T_r_V, v_r_V1, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y)

        # K=5 ensemble (same pipeline as make_parity_figure.py / benchmark_pareto.evaluate_ensemble)
        out_L_ens = ensemble.forward_at_experimental_point(T_r_L, P_exp, x, g1, g2, T_c_mix_x, v_c_mix_x)
        out_V_ens = ensemble.forward_at_experimental_point(T_r_V, P_exp, y, g1, g2, T_c_mix_y, v_c_mix_y)

        for i in range(bsz):
            r_single = masked_isofugacity_loss(out_L_single["ln_phi"][i:i + 1], out_V_single["ln_phi"][i:i + 1],
                                                x[i:i + 1], y[i:i + 1]).item()
            r_ens = masked_isofugacity_loss(out_L_ens["ln_phi_mean"][i:i + 1], out_V_ens["ln_phi_mean"][i:i + 1],
                                             x[i:i + 1], y[i:i + 1]).item()
            P_exp_i = P_exp[i].item()
            for branch, out in (("liquid", out_L_ens), ("vapor", out_V_ens)):
                P_hat = out["P_mean"][i].item()
                P_std = out["P_std"][i].item()
                rel_err = abs(P_hat - P_exp_i) / P_exp_i if P_exp_i != 0 else float("nan")
                rows.append({
                    "fluid": fluids[i], "branch": branch,
                    "P_exp": P_exp_i, "P_ensemble_mean": P_hat, "P_ensemble_std": P_std,
                    "abs_rel_pressure_error": rel_err,
                    "isofugacity_residual_single": r_single, "isofugacity_residual_ensemble": r_ens,
                })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble-dir", type=str, default=None,
                         help="Directory containing member_0..K-1.pt. Defaults to the production "
                              "ensemble (ensemble_evaluator.ENSEMBLE_DIR) if not given.")
    parser.add_argument("--out-csv", type=str, default=str(RESULTS_CSV),
                         help="Where to write the per-point diagnostic CSV.")
    parser.add_argument("--skip-figures", action="store_true",
                         help="Only write the per-point CSV; skip regenerating the manuscript "
                              "figures (residual_histogram.pdf/calibration_scatter.pdf). Use this "
                              "for reproducibility re-runs against non-production ensembles so the "
                              "real manuscript figures are never overwritten.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ensemble_dir = Path(args.ensemble_dir) if args.ensemble_dir is not None else None
    rows = compute_per_point(device, ensemble_dir=ensemble_dir)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[diagnostic] wrote {out_csv} ({len(rows)} branch-evaluations)", file=sys.stderr)

    if args.skip_figures:
        resid_single = np.array([r["isofugacity_residual_single"] for r in rows[::2]])
        resid_ens = np.array([r["isofugacity_residual_ensemble"] for r in rows[::2]])
        print(f"[diagnostic] median single={np.median(np.clip(resid_single, 1e-16, None)):.4e} "
              f"ensemble={np.median(np.clip(resid_ens, 1e-16, None)):.4e}  "
              f"mean single={np.mean(resid_single):.4e} ensemble={np.mean(resid_ens):.4e}", file=sys.stderr)
        return 0

    # --- (a) residual histogram, one value per point (900), not per branch ---
    # Liquid/vapor branch rows are written back-to-back per point above, and the
    # isofugacity residual is a single per-point quantity (shared by both rows),
    # so take every 2nd row to get one value per experimental point.
    resid_single = np.array([r["isofugacity_residual_single"] for r in rows[::2]])
    resid_ens = np.array([r["isofugacity_residual_ensemble"] for r in rows[::2]])
    floor = 1e-16
    resid_single = np.clip(resid_single, floor, None)
    resid_ens = np.clip(resid_ens, floor, None)

    bins = np.logspace(-16, 2, 37)
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=600)
    ax.hist(resid_single, bins=bins, color=COLOR_SINGLE, alpha=0.6, label="Single model")
    ax.hist(resid_ens, bins=bins, color=COLOR_ENSEMBLE, alpha=0.6, label="Ensemble mean ($K$=5)")
    ax.set_xscale("log")
    ax.set_xlabel("Isofugacity residual (Huber, dimensionless)", fontsize=14)
    ax.set_ylabel("Number of experimental points", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, which="major", axis="x", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=12.5, loc="upper right", frameon=False)
    n_machine_precision = int(np.sum(resid_ens <= floor))
    ax.annotate(f"machine precision\n({n_machine_precision}/900 ensemble points)",
                xy=(floor * 3, ax.get_ylim()[1] * 0.42), xytext=(floor * 400, ax.get_ylim()[1] * 0.62),
                fontsize=11, ha="left",
                arrowprops=dict(arrowstyle="->", color="0.25", linewidth=1.1))
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "residual_histogram.pdf")
    fig.savefig(OUT_DIR / "residual_histogram.png")
    print(f"wrote {OUT_DIR / 'residual_histogram.pdf'}", file=sys.stderr)
    print(f"[diagnostic] median single={np.median(resid_single):.4e} ensemble={np.median(resid_ens):.4e}  "
          f"mean single={np.mean(resid_single):.4e} ensemble={np.mean(resid_ens):.4e}", file=sys.stderr)

    # --- (b) calibration: ensemble P_std vs. abs relative pressure error ---
    # REDESIGNED (2026-07-19, user feedback): binned-median trend with an
    # interquartile shaded band, adopted from make_figure9_alternatives.py's
    # alt_c_binned_trend, replacing a raw scatter of 1800 semi-transparent
    # points that was hard to read as a single trend. The individual raw
    # points are kept in the background (explicitly labeled, not left
    # unexplained) so the underlying data is still visible alongside the
    # summarized trend.
    P_std_frac = np.array([r["P_ensemble_std"] / r["P_exp"] if r["P_exp"] != 0 else np.nan for r in rows])
    rel_err = np.array([r["abs_rel_pressure_error"] for r in rows])
    finite = np.isfinite(P_std_frac) & np.isfinite(rel_err) & (P_std_frac > 0) & (rel_err > 0)
    P_std_frac, rel_err = P_std_frac[finite], rel_err[finite]

    log_std, log_err = np.log10(P_std_frac), np.log10(rel_err)
    corr = np.corrcoef(log_std, log_err)[0, 1]

    bins = np.linspace(log_std.min(), log_std.max(), 16)
    bin_idx = np.digitize(log_std, bins)
    centers, medians, q25, q75 = [], [], [], []
    for i in range(1, len(bins)):
        m = bin_idx == i
        if m.sum() < 5:
            continue
        centers.append(10 ** ((bins[i - 1] + bins[i]) / 2))
        vals = rel_err[m]
        medians.append(np.median(vals))
        q25.append(np.percentile(vals, 25))
        q75.append(np.percentile(vals, 75))

    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=600)
    ax.scatter(P_std_frac, rel_err, s=9, alpha=0.15, color="0.55", linewidths=0,
               label="Individual points ($n$=%d)" % finite.sum(), zorder=1)
    ax.fill_between(centers, q25, q75, color=COLOR_ENSEMBLE, alpha=0.25, zorder=2,
                     label="Interquartile range (binned)")
    ax.plot(centers, medians, color=COLOR_ENSEMBLE, marker="o", markersize=5, linewidth=2,
            zorder=3, label="Median (binned)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Ensemble std. of predicted pressure / experimental pressure", fontsize=13)
    ax.set_ylabel("Absolute relative pressure error", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, loc="upper left", frameon=False, markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "calibration_scatter.pdf")
    fig.savefig(OUT_DIR / "calibration_scatter.png")
    print(f"wrote {OUT_DIR / 'calibration_scatter.pdf'}", file=sys.stderr)
    print(f"[diagnostic] Pearson correlation (log-log) between ensemble relative std and "
          f"absolute relative pressure error, n={finite.sum()}: {corr:.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
