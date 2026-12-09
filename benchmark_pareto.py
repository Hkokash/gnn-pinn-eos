"""
Milestone 4, Metric 3: accuracy-vs-cost Pareto frontier.

Evaluates BOTH methods on the REAL experimental dataset
(experimental_vle.sqlite, via ExperimentalVLEDataset - Milestone 3b),
not synthetic data, since accuracy claims must be validated against
real measurements to mean anything.

ACCURACY METRIC - CORRECTED (2026-07-09, see decisions.log): the first
version of this script scored accuracy as |P_hat - P_exp| / P_exp,
where P_hat was computed by solving the EoS for a volume AT P_exp and
then algebraically converting that volume back to a pressure. That is
circular for the classical baseline: solve_cubic_volume_roots_classical
takes P_exp as an INPUT and returns whichever v makes P(v) = P_exp
exactly (up to float precision) BY CONSTRUCTION, for ANY k_ij - so the
"MAPE" was ~1e-5% regardless of whether k_ij was any good, which is not
an accuracy measurement at all. (For the GNN-PINN side the same
circularity was only partially masked by the fact that it gets exactly
ONE Newton step toward P_exp rather than an exact algebraic inversion -
still not the right quantity to be scoring.)

The metric that is actually physically meaningful - and the one this
project's own Stage 2 training already optimizes (see train_stage2.py
stage2_loss) - is the ISOFUGACITY RESIDUAL:
    sum_i (ln(phi_i^L) + ln(x_i) - ln(phi_i^V) - ln(y_i))^2
evaluated at the liquid branch (composition x, T_r_L) and vapor branch
(composition y, T_r_V), both solved AT THE SAME EXPERIMENTAL PRESSURE
P_exp. This is non-circular: nothing about solving each phase's volume
at P_exp guarantees the two phases' fugacities MATCH EACH OTHER - that
match (or lack of it) is exactly what a good k_ij (classical) or a good
learned potential surface (GNN-PINN) is responsible for producing.
Reuses losses.masked_isofugacity_loss (already validated in Stage 2)
rather than reimplementing the masking logic for a second time.

For the classical baseline, ln(phi_i) comes from pr_baseline.pr_ln_phi -
the standard closed-form PR fugacity coefficient, cross-validated
against this project's own autograd ground truth (see pr_baseline.py
docstring) to ~1e-6 agreement before being trusted here.

Cost axis: measured wall-clock time per point (seconds/point) at a
fixed representative batch size, using the same timing harness as
benchmark_throughput.py - not a FLOP estimate, so it reflects actually
achievable throughput.

NOTE ON MODEL WEIGHTS: as of this script's initial implementation
(2026-07-09), train_stage1.py / train_stage2.py had only been
smoke-tested, with no checkpoint saved - since fixed (Milestone 5,
2026-07-10/11): --checkpoint now defaults to the real, converged
stage2_finetune_best.pt, and the K=5 ensemble (ensemble/member_0..4.pt)
is evaluated automatically whenever that directory exists (see
evaluate_ensemble / EnsembleNeuralEoS in ensemble_evaluator.py). If
neither is found, this script still runs with freshly-initialized
weights for mechanics validation only, same as before, with the same
explicit warning in the printed output.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import ENSEMBLE_DIR, EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from flash_proxy import DirectVolumeProxy, solve_volume_nstep  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from losses import masked_isofugacity_loss  # noqa: E402
from pr_baseline import KijANN, pr_ln_phi, solve_cubic_volume_roots_classical  # noqa: E402
from train_stage1 import ModelBundle, MODELS_DIR  # noqa: E402


def _summarize_residuals(residuals: list[torch.Tensor], n_points: int, elapsed: float) -> dict:
    """Filters non-finite per-point residuals before aggregating - found
    during Milestone 4 smoke-testing (2026-07-09, see decisions.log) that
    the classical baseline's isofugacity residual came out NaN overall
    even though the median was a perfectly reasonable ~6e-7: a handful of
    real experimental points (extreme T/P, near-degenerate Cardano roots
    with the untrained k_ij~=0 baseline) produced a single NaN residual
    that poisoned torch.mean() over the whole dataset. The NaN RATE is
    itself a meaningful robustness diagnostic (see benchmark_convergence.py)
    and is reported here rather than silently dropped."""
    all_resid = torch.stack(residuals)
    finite_mask = torch.isfinite(all_resid)
    n_finite = int(finite_mask.sum().item())
    finite_resid = all_resid[finite_mask]
    return {
        "isofugacity_residual_mean": float(finite_resid.mean().item()) if n_finite else float("nan"),
        "isofugacity_residual_median": float(finite_resid.median().item()) if n_finite else float("nan"),
        "rate_nonfinite": 1.0 - n_finite / max(n_points, 1),
        "n_points": n_points, "sec_per_point": elapsed / max(n_points, 1),
    }


def evaluate_gnn_pinn(model: ModelBundle, proxy: DirectVolumeProxy, loader: DataLoader, device: str) -> dict:
    """NOTE: deliberately NOT wrapped in torch.no_grad() - see
    benchmark_throughput.py's _time_it docstring: compute_pressure_and_derivative
    / forward_properties need grad tracking enabled internally even though
    nothing here calls .backward()."""
    residuals = []
    n_points = 0
    t0 = time.perf_counter()
    for batch in loader:
        T_r_L = batch["T_r_L"].to(device)
        T_r_V = batch["T_r_V"].to(device)
        T_c_mix_x = batch["T_c_mix_x"].to(device)
        T_c_mix_y = batch["T_c_mix_y"].to(device)
        v_c_mix_x = batch["v_c_mix_x"].to(device)
        v_c_mix_y = batch["v_c_mix_y"].to(device)
        P_exp = batch["P_exp"].to(device)
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)

        h_1 = model.gnn(g1.x, g1.edge_index, g1.edge_attr, g1.batch)
        h_2 = model.gnn(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
        k_12 = model.gsml(h_1, h_2)

        log_P = torch.log(P_exp.clamp(min=1.0))
        v_r_L0, _ = proxy(T_r_L, log_P, x, h_1, h_2)
        _, v_r_V0 = proxy(T_r_V, log_P, y, h_1, h_2)
        v_r_L1 = solve_volume_nstep(model.eos, T_r_L, P_exp, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x, v_r_L0, n_steps=10)
        v_r_V1 = solve_volume_nstep(model.eos, T_r_V, P_exp, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y, v_r_V0, n_steps=10)

        out_L = model.eos.forward_properties(T_r_L, v_r_L1, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x)
        out_V = model.eos.forward_properties(T_r_V, v_r_V1, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y)

        # per-point residual (not the batch-mean loss) so we can aggregate a
        # dataset-wide mean/median afterward, same isofugacity formula as
        # train_stage2.py's stage2_loss (masked_isofugacity_loss internally
        # averages over components; call once per point to keep per-point granularity)
        for i in range(x.shape[0]):
            r = masked_isofugacity_loss(out_L["ln_phi"][i:i + 1], out_V["ln_phi"][i:i + 1],
                                         x[i:i + 1], y[i:i + 1])
            residuals.append(r.detach().cpu())
        n_points += x.shape[0]
    elapsed = time.perf_counter() - t0
    return _summarize_residuals(residuals, n_points, elapsed)


@torch.no_grad()
def evaluate_classical(gnn, kij_ann: KijANN, loader: DataLoader, device: str) -> dict:
    residuals = []
    n_points = 0
    t0 = time.perf_counter()
    for batch in loader:
        T_r_L = batch["T_r_L"].to(device)
        T_r_V = batch["T_r_V"].to(device)
        T_c_mix_x = batch["T_c_mix_x"].to(device)
        T_c_mix_y = batch["T_c_mix_y"].to(device)
        P_exp = batch["P_exp"].to(device)
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        Tc = batch["Tc"].to(device)
        Pc = batch["Pc"].to(device)
        omega = batch["omega"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)

        h_1 = gnn(g1.x, g1.edge_index, g1.edge_attr, g1.batch)
        h_2 = gnn(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
        k_ij = kij_ann(h_1, h_2)

        # T_c_mix_x/y are the x-/y-composition pseudocritical temperatures
        # (see experimental_dataset.py) - used only to convert the stored
        # T_r_L/T_r_V back to absolute T; the classical solver needs
        # absolute T/P and PER-COMPONENT Tc/Pc/omega (not the pre-mixed
        # pseudocritical), since it re-mixes them itself.
        T_abs_L = T_r_L * T_c_mix_x
        T_abs_V = T_r_V * T_c_mix_y
        roots_L = solve_cubic_volume_roots_classical(T_abs_L, P_exp, x, Tc, Pc, omega, k_ij)
        roots_V = solve_cubic_volume_roots_classical(T_abs_V, P_exp, y, Tc, Pc, omega, k_ij)

        ln_phi_L = pr_ln_phi(T_abs_L, P_exp, x, Tc, Pc, omega, k_ij, roots_L["Z_L"])
        ln_phi_V = pr_ln_phi(T_abs_V, P_exp, y, Tc, Pc, omega, k_ij, roots_V["Z_V"])

        for i in range(x.shape[0]):
            r = masked_isofugacity_loss(ln_phi_L[i:i + 1], ln_phi_V[i:i + 1], x[i:i + 1], y[i:i + 1])
            residuals.append(r.detach().cpu())
        n_points += x.shape[0]
    elapsed = time.perf_counter() - t0
    return _summarize_residuals(residuals, n_points, elapsed)


def evaluate_ensemble(ensemble: EnsembleNeuralEoS, loader: DataLoader, device: str) -> dict:
    """K=5 ensemble accuracy: isofugacity residual computed on the
    ENSEMBLE MEAN prediction (ln_phi_mean for the liquid branch vs
    ln_phi_mean for the vapor branch - each branch's mean is itself
    computed from K internally-self-consistent per-member forward
    passes, see EnsembleNeuralEoS.forward_at_experimental_point), plus
    the mean epistemic Z-std as a UQ-band diagnostic. Reporting accuracy
    on the ensemble mean (not any single member) is standard deep-
    ensemble practice - the mean IS the ensemble's predictive output."""
    residuals = []
    z_std_samples = []
    n_points = 0
    t0 = time.perf_counter()
    for batch in loader:
        T_r_L = batch["T_r_L"].to(device)
        T_r_V = batch["T_r_V"].to(device)
        T_c_mix_x = batch["T_c_mix_x"].to(device)
        T_c_mix_y = batch["T_c_mix_y"].to(device)
        v_c_mix_x = batch["v_c_mix_x"].to(device)
        v_c_mix_y = batch["v_c_mix_y"].to(device)
        P_exp = batch["P_exp"].to(device)
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)

        out_L = ensemble.forward_at_experimental_point(T_r_L, P_exp, x, g1, g2, T_c_mix_x, v_c_mix_x)
        out_V = ensemble.forward_at_experimental_point(T_r_V, P_exp, y, g1, g2, T_c_mix_y, v_c_mix_y)

        for i in range(x.shape[0]):
            r = masked_isofugacity_loss(out_L["ln_phi_mean"][i:i + 1], out_V["ln_phi_mean"][i:i + 1],
                                         x[i:i + 1], y[i:i + 1])
            residuals.append(r.detach().cpu())
        z_std_samples.append(out_L["Z_std"].mean().item())
        z_std_samples.append(out_V["Z_std"].mean().item())
        n_points += x.shape[0]
    elapsed = time.perf_counter() - t0
    summary = _summarize_residuals(residuals, n_points, elapsed)
    summary["mean_Z_epistemic_std"] = float(sum(z_std_samples) / len(z_std_samples))
    return summary


def generate_pareto_data(checkpoint_path: str | None, device: str,
                          ensemble_dir: Path | None = ENSEMBLE_DIR) -> list[dict]:
    # DATA-LEAKAGE FIX (peer_review_report.md 2.1): evaluate only on the
    # fixed, held-out test split - see held_out_split.py.
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_experimental)

    model = ModelBundle().to(device).eval()
    proxy = DirectVolumeProxy().to(device).eval()
    kij_ann = KijANN().to(device).eval()

    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        proxy.load_state_dict(ckpt["proxy"])
        if "kij_ann" in ckpt:
            kij_ann.load_state_dict(ckpt["kij_ann"])
        print(f"[benchmark_pareto] loaded checkpoint from {checkpoint_path}", file=sys.stderr)
    else:
        print("[benchmark_pareto] WARNING: no --checkpoint given - running with UNTRAINED weights. "
              "Isofugacity-residual numbers below validate script mechanics only, not model accuracy.",
              file=sys.stderr)

    gnn_pinn_result = evaluate_gnn_pinn(model, proxy, loader, device)
    classical_result = evaluate_classical(model.gnn, kij_ann, loader, device)

    rows = [
        {"method": "gnn_pinn", **gnn_pinn_result, "checkpoint_used": checkpoint_path is not None},
        {"method": "classical_kij_ann", **classical_result, "checkpoint_used": checkpoint_path is not None},
    ]

    if ensemble_dir is not None and ensemble_dir.exists() and any(ensemble_dir.glob("member_*.pt")):
        ensemble = EnsembleNeuralEoS(ensemble_dir=ensemble_dir).to(device)
        print(f"[benchmark_pareto] loaded K={ensemble.K} ensemble from {ensemble_dir}", file=sys.stderr)
        ensemble_result = evaluate_ensemble(ensemble, loader, device)
        rows.append({"method": "gnn_pinn_ensemble_k5", **ensemble_result, "checkpoint_used": True})
    else:
        print(f"[benchmark_pareto] no ensemble found at {ensemble_dir} - skipping ensemble evaluation",
              file=sys.stderr)

    for r in rows:
        extra = f"  Z_epistemic_std={r['mean_Z_epistemic_std']:.4e}" if "mean_Z_epistemic_std" in r else ""
        print(f"[pareto] {r['method']:>20s}  isofugacity_resid(mean)={r['isofugacity_residual_mean']:.4e}  "
              f"(median)={r['isofugacity_residual_median']:.4e}  rate_nonfinite={r['rate_nonfinite']:.4f}  "
              f"n={r['n_points']}  sec/point={r['sec_per_point']:.3e}{extra}", file=sys.stderr)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=str(MODELS_DIR / "stage2_finetune_best.pt"),
                         help="Path to a torch.save'd dict with 'model'/'proxy'/'kij_ann' state_dicts. "
                              "Defaults to the converged single-model checkpoint; if not found, runs with "
                              "untrained weights (mechanics validation only).")
    parser.add_argument("--ensemble-dir", type=str, default=str(ENSEMBLE_DIR),
                         help="Directory containing member_0..K-1.pt. Skipped if empty/missing.")
    parser.add_argument("--skip-ensemble", action="store_true")
    parser.add_argument("--out", type=str,
                         default=str(Path(__file__).resolve().parents[2] / "03-computation" / "results"
                                     / "benchmark_pareto.csv"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[benchmark_pareto] device={device}", file=sys.stderr)

    checkpoint_path = args.checkpoint if Path(args.checkpoint).exists() else None
    ensemble_dir = None if args.skip_ensemble else Path(args.ensemble_dir)
    rows = generate_pareto_data(checkpoint_path, device, ensemble_dir=ensemble_dir)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_keys = list(dict.fromkeys(k for r in rows for k in r.keys()))  # union, insertion-ordered
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[benchmark_pareto] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
