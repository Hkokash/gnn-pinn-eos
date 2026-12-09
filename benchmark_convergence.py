"""
Milestone 4, Metric 2: numerical robustness (reframed from "convergence").

STRATEGIC REFRAME (PI decision, 2026-07-08, see decisions.log): neither
this project's Direct-Flash-Proxy-plus-one-Newton-step pipeline NOR the
classical Cardano baseline is a multi-iteration solver, so "iterations
until convergence" is not meaningful for either one. What this script
actually measures is ROBUSTNESS, evaluated on a stress-test batch
concentrated near the critical region (T_r in [0.9, 1.1] - see
benchmark_utils.sample_near_critical), where PR cubic root-finding is
most numerically delicate (discriminant near zero, near-degenerate
roots):

  (1) Classical baseline: rate of unphysical Cardano roots - NaN,
      or volume at/below the mixture co-volume b_mix (a root Cardano's
      formula can return in numerically degenerate cases, since nothing
      in the closed-form algebra enforces v > b_mix).

  (2) GNN-PINN pipeline: rate of unphysical single-Newton-step outputs
      (NaN volume, NaN pressure, or Z<=0) PLUS the distribution of the
      post-step relative pressure residual |P_hat - P_exp| / P_exp -
      since this pipeline gets exactly ONE correction step by design
      (see flash_proxy.py), "robustness" here means how often that one
      step lands acceptably close to the target pressure, not whether
      an iteration limit was exceeded.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_utils import BenchmarkBatchSource, load_trained_single_model  # noqa: E402
from ensemble_evaluator import ENSEMBLE_DIR, EnsembleNeuralEoS  # noqa: E402
from flash_proxy import DirectVolumeProxy, solve_volume_nstep  # noqa: E402
from pr_baseline import KijANN, pr_mixture_ab, solve_cubic_volume_roots_classical  # noqa: E402
from train_stage1 import ModelBundle  # noqa: E402


@torch.no_grad()
def classical_robustness(gnn, kij_ann: KijANN, batch: dict) -> dict:
    g1, g2 = batch["batch_g1"], batch["batch_g2"]
    h_1 = gnn(g1.x, g1.edge_index, g1.edge_attr, g1.batch)
    h_2 = gnn(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
    k_ij = torch.zeros(h_1.shape[0], 1, device=h_1.device)  # plain PR reference (k_ij-ANN was never trained)

    roots = solve_cubic_volume_roots_classical(batch["T_abs"], batch["P_abs"], batch["z"],
                                                batch["Tc"], batch["Pc"], batch["omega"], k_ij)
    _, b_mix = pr_mixture_ab(batch["T_abs"], batch["Tc"], batch["Pc"], batch["omega"], batch["z"], k_ij)

    n = batch["T_abs"].shape[0]
    unphysical = torch.zeros(n, dtype=torch.bool, device=batch["T_abs"].device)
    for v in (roots["v_L"], roots["v_V"]):
        unphysical = unphysical | torch.isnan(v).squeeze(1) | (v <= b_mix).squeeze(1)
    return {"n": n, "n_unphysical": int(unphysical.sum().item()),
            "rate_unphysical": float(unphysical.float().mean().item())}


def gnn_pinn_robustness(model: ModelBundle, proxy: DirectVolumeProxy, batch: dict,
                         residual_threshold: float = 0.05) -> dict:
    """NOTE: deliberately NOT wrapped in torch.no_grad() - see
    benchmark_throughput.py's _time_it docstring: compute_pressure_and_derivative
    needs grad tracking enabled internally even though nothing here calls
    .backward()."""
    g1, g2 = batch["batch_g1"], batch["batch_g2"]
    h_1 = model.gnn(g1.x, g1.edge_index, g1.edge_attr, g1.batch)
    h_2 = model.gnn(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
    k_12 = model.gsml(h_1, h_2)

    log_P = torch.log(batch["P_abs"].clamp(min=1.0))
    v_r_L0, v_r_V0 = proxy(batch["T_r"], log_P, batch["z"], h_1, h_2)
    v_r_L1 = solve_volume_nstep(model.eos, batch["T_r"], batch["P_abs"], batch["z"], h_1, h_2, k_12,
                                 batch["T_c_mix"], batch["v_c_mix"], v_r_L0, n_steps=10)
    v_r_V1 = solve_volume_nstep(model.eos, batch["T_r"], batch["P_abs"], batch["z"], h_1, h_2, k_12,
                                 batch["T_c_mix"], batch["v_c_mix"], v_r_V0, n_steps=10)

    n = batch["T_abs"].shape[0]
    unphysical = torch.zeros(n, dtype=torch.bool, device=batch["T_abs"].device)
    residuals = []
    for v_r in (v_r_L1, v_r_V1):
        pz = model.eos.compute_pressure_and_derivative(batch["T_r"], v_r, batch["z"], h_1, h_2, k_12,
                                                         batch["T_c_mix"], batch["v_c_mix"])
        Z, P_hat = pz["Z"], pz["P"]
        unphysical = (unphysical | torch.isnan(v_r).squeeze(1) | torch.isnan(P_hat).squeeze(1)
                      | (Z <= 0).squeeze(1))
        rel_resid = torch.abs(P_hat - batch["P_abs"]) / batch["P_abs"].clamp(min=1.0)
        residuals.append(rel_resid)
    all_resid = torch.cat(residuals, dim=1)
    not_converged = (all_resid > residual_threshold).any(dim=1)
    return {
        "n": n, "n_unphysical": int(unphysical.sum().item()),
        "rate_unphysical": float(unphysical.float().mean().item()),
        "rate_residual_exceeds_threshold": float(not_converged.float().mean().item()),
        "median_relative_pressure_residual": float(all_resid.median().item()),
    }


def ensemble_robustness(ensemble: EnsembleNeuralEoS, batch: dict, residual_threshold: float = 0.05) -> dict:
    """Reuses gnn_pinn_robustness UNCHANGED, once per ensemble member -
    not a new duplicate implementation. Reports the per-member rates'
    mean/min/max: robustness is fundamentally a property of an
    INDIVIDUAL model's Newton step / Z prediction, so the natural
    ensemble-level summary is the spread across members, not a single
    pooled statistic that would obscure whether instability is uniform
    or concentrated in specific members (e.g. members 2/3 - see
    decisions.log's ensemble completion note on their comparatively
    worse Stage 2 convergence)."""
    per_member_unphysical = []
    per_member_residual = []
    for model, proxy in zip(ensemble.models, ensemble.proxies):
        r = gnn_pinn_robustness(model, proxy, batch, residual_threshold)
        per_member_unphysical.append(r["rate_unphysical"])
        per_member_residual.append(r["rate_residual_exceeds_threshold"])
    return {
        "mean_rate_unphysical": sum(per_member_unphysical) / len(per_member_unphysical),
        "min_rate_unphysical": min(per_member_unphysical),
        "max_rate_unphysical": max(per_member_unphysical),
        "mean_rate_residual_exceeds_5pct": sum(per_member_residual) / len(per_member_residual),
    }


def benchmark_critical_robustness(batch_size: int, device: str, n_trials: int = 5,
                                   ensemble_dir: Path | None = ENSEMBLE_DIR) -> list[dict]:
    source = BenchmarkBatchSource(device)
    model, proxy = load_trained_single_model(device, log_prefix="[robustness]")
    kij_ann = KijANN().to(device).eval()

    ensemble = None
    if ensemble_dir is not None and ensemble_dir.exists() and any(ensemble_dir.glob("member_*.pt")):
        ensemble = EnsembleNeuralEoS(ensemble_dir=ensemble_dir).to(device)
        print(f"[robustness] loaded K={ensemble.K} ensemble from {ensemble_dir}", file=sys.stderr)
    else:
        print(f"[robustness] no ensemble found at {ensemble_dir} - skipping ensemble robustness", file=sys.stderr)

    results = []
    for trial in range(n_trials):
        batch = source.sample_near_critical(batch_size, seed=trial)
        classical = classical_robustness(model.gnn, kij_ann, batch)
        gnn_pinn = gnn_pinn_robustness(model, proxy, batch)
        row = {
            "trial": trial, "n": batch_size,
            "classical_rate_unphysical": classical["rate_unphysical"],
            "gnn_pinn_rate_unphysical": gnn_pinn["rate_unphysical"],
            "gnn_pinn_rate_residual_exceeds_5pct": gnn_pinn["rate_residual_exceeds_threshold"],
            "gnn_pinn_median_relative_pressure_residual": gnn_pinn["median_relative_pressure_residual"],
        }
        log_line = (f"[robustness] trial={trial}  classical_unphysical={row['classical_rate_unphysical']:.4f}  "
                    f"gnn_pinn_unphysical={row['gnn_pinn_rate_unphysical']:.4f}  "
                    f"gnn_pinn_residual>5%={row['gnn_pinn_rate_residual_exceeds_5pct']:.4f}  "
                    f"median_resid={row['gnn_pinn_median_relative_pressure_residual']:.4e}")
        if ensemble is not None:
            ens = ensemble_robustness(ensemble, batch)
            row["ensemble_mean_rate_unphysical"] = ens["mean_rate_unphysical"]
            row["ensemble_min_rate_unphysical"] = ens["min_rate_unphysical"]
            row["ensemble_max_rate_unphysical"] = ens["max_rate_unphysical"]
            row["ensemble_mean_rate_residual_exceeds_5pct"] = ens["mean_rate_residual_exceeds_5pct"]
            log_line += (f"  ensemble_unphysical(mean/min/max)="
                         f"{ens['mean_rate_unphysical']:.4f}/{ens['min_rate_unphysical']:.4f}/"
                         f"{ens['max_rate_unphysical']:.4f}")
        results.append(row)
        print(log_line, file=sys.stderr)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble-dir", type=str, default=str(ENSEMBLE_DIR),
                         help="Directory containing member_0..K-1.pt. Skipped if empty/missing.")
    parser.add_argument("--skip-ensemble", action="store_true")
    parser.add_argument("--out", type=str,
                         default=str(Path(__file__).resolve().parents[2] / "03-computation" / "results"
                                     / "benchmark_convergence.csv"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[benchmark_convergence] device={device}", file=sys.stderr)
    ensemble_dir = None if args.skip_ensemble else Path(args.ensemble_dir)
    results = benchmark_critical_robustness(batch_size=2000, device=device, ensemble_dir=ensemble_dir)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"[benchmark_convergence] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
