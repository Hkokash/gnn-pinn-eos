"""
Milestone 4, Metric 1: GPU-batched throughput scaling.

STRATEGIC REFRAME (PI decision, 2026-07-08, see decisions.log): Cardano's
method is closed-form, not iterative, so the originally-envisioned "our
model beats N iterations of SSI" framing does not apply to the volume
solve step - both the GNN-PINN flash pipeline (Direct Flash Proxy + one
Newton correction, see flash_proxy.py) and the classical Cardano
baseline are O(1) per point. The comparison that remains meaningful,
and the one implemented here, is BATCH THROUGHPUT ON GPU as a function
of batch size M: does the GNN-PINN pipeline's larger, fully-batched
compute graph (GNN message passing + GSML + PINN forward/backward-mode
autograd for two derivatives) pay for itself at scale via GPU
vectorization, or does the classical solver's cheaper per-point
arithmetic win regardless of batch size? Measured honestly for both -
the result is not assumed in either direction.

Both pipelines are timed doing the FULL two-root flash (liquid +
vapor), not just one branch, so the comparison is apples-to-apples: the
classical Cardano solver always returns both roots from a single call,
so the GNN-PINN side runs its Newton correction on both the proxy's
liquid AND vapor guesses to match.
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_utils import BenchmarkBatchSource, load_trained_single_model  # noqa: E402
from ensemble_evaluator import ENSEMBLE_DIR, EnsembleNeuralEoS  # noqa: E402
from flash_proxy import DirectVolumeProxy, solve_volume_nstep  # noqa: E402
from pr_baseline import KijANN, solve_cubic_volume_roots_classical  # noqa: E402
from train_stage1 import ModelBundle  # noqa: E402


def _run_gnn_pinn_once(model: ModelBundle, proxy: DirectVolumeProxy, batch: dict):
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
    out_L = model.eos.forward_properties(batch["T_r"], v_r_L1, batch["z"], h_1, h_2, k_12,
                                          batch["T_c_mix"], batch["v_c_mix"])
    out_V = model.eos.forward_properties(batch["T_r"], v_r_V1, batch["z"], h_1, h_2, k_12,
                                          batch["T_c_mix"], batch["v_c_mix"])
    return out_L, out_V


def _run_ensemble_once(ensemble: EnsembleNeuralEoS, batch: dict):
    """K=5 ensemble equivalent of _run_gnn_pinn_once - same both-branch
    Newton-flash flow, but run once per ensemble member internally (see
    EnsembleNeuralEoS.forward_at_experimental_point) and aggregated.
    Timing this honestly shows the ~K x cost of ensemble UQ, which is a
    real, expected tradeoff (uncertainty quantification is not free) -
    not hidden or averaged away."""
    g1, g2 = batch["batch_g1"], batch["batch_g2"]
    out_L = ensemble.forward_at_experimental_point(batch["T_r"], batch["P_abs"], batch["z"], g1, g2,
                                                     batch["T_c_mix"], batch["v_c_mix"])
    out_V = ensemble.forward_at_experimental_point(batch["T_r"], batch["P_abs"], batch["z"], g1, g2,
                                                     batch["T_c_mix"], batch["v_c_mix"])
    return out_L, out_V


def _run_classical_once(gnn, kij_ann: KijANN, batch: dict):
    g1, g2 = batch["batch_g1"], batch["batch_g2"]
    h_1 = gnn(g1.x, g1.edge_index, g1.edge_attr, g1.batch)
    h_2 = gnn(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
    k_ij = kij_ann(h_1, h_2)
    return solve_cubic_volume_roots_classical(batch["T_abs"], batch["P_abs"], batch["z"],
                                               batch["Tc"], batch["Pc"], batch["omega"], k_ij)


def _time_it(fn, n_repeats: int, device: str) -> tuple[float, float]:
    """NOTE: deliberately NOT wrapped in torch.no_grad() - the GNN-PINN
    pipeline's own physics (UnifiedNeuralEoS.compute_pressure_and_derivative,
    see unified_model.py) computes P and dP/dv via torch.autograd.grad
    internally (a double-backward trick, not a stored analytical formula),
    which requires grad tracking to be enabled even at inference time.
    Wrapping this in no_grad() silently breaks with 'element 0 of tensors
    does not require grad' - caught during Milestone 4 smoke-testing,
    2026-07-09 (see decisions.log). No .backward() is ever called here, so
    no optimizer step occurs; the small per-call autograd graphs are freed
    by normal Python GC once each iteration's local variables go out of
    scope.

    Returns (sec_per_call, peak_mem_gb) - peak_mem_gb ADDED 2026-07-11
    (Milestone 5, see decisions.log): a manuscript-bound comparison table
    initially included a "Memory Footprint" column with numbers that
    turned out not to correspond to any actual measurement by this
    script (none of the three benchmark scripts tracked GPU memory at
    all before this) - genuinely measured here via
    torch.cuda.max_memory_allocated() rather than reported as an
    estimate or reused from an unrelated context (Stage 1 TRAINING
    memory, a different workload entirely)."""
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(2):  # warmup: exclude CUDA context/kernel-compile overhead from the measurement
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / n_repeats
    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    return elapsed, peak_mem_gb


def _time_it_chunked(fn, total_M: int, chunk_size: int, source, seed_base: int,
                      device: str, n_repeats: int = 2) -> tuple[float, float]:
    """Genuinely measures aggregate throughput at total_M by executing in
    SEQUENTIAL chunks of chunk_size (each an independent i.i.d. sample),
    summing wall time across all chunks - i.e. actual batch-size chunking
    (as suggested for handling the VRAM ceiling), not an algebraic
    extrapolation from a smaller batch size's measured rate. Chunk data
    is pre-sampled BEFORE timing starts, matching _time_it's isolation of
    GPU compute time from CPU-side data sampling. Returns
    (aggregate_pts_per_sec_time... - actually returns (sec_per_M_points,
    peak_mem_gb) for interface symmetry with _time_it, i.e. divide
    total_M by the first return value to get points/sec."""
    n_chunks = math.ceil(total_M / chunk_size)
    chunk_batches = [source.sample(min(chunk_size, total_M - i * chunk_size), seed=seed_base + i)
                      for i in range(n_chunks)]

    def run_all_chunks():
        for b in chunk_batches:
            fn(b)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    run_all_chunks()  # warmup
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_repeats):
        run_all_chunks()
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / n_repeats
    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    return elapsed, peak_mem_gb


# K=5 ensemble memory scales ~linearly at ~1.06MB/point (measured empirically,
# 2026-07-11, see decisions.log: 5 members x 2 branches x several retained
# double-backward autograd graphs each - a real, not-a-bug memory cost of
# ensemble UQ). M=100,000 (the single-model/classical ceiling, ~0.1-0.6GB on
# this 8GB RTX 5060) needs >100GB for the ensemble and hard OOMs. Capped
# separately here rather than crashing the whole sweep; the ensemble is
# still timed across the full range that DOES fit, so the scaling trend is
# still captured, just not out to the same maximum M as the cheaper methods.
ENSEMBLE_MAX_BATCH_SIZE = 3_000


def benchmark_throughput_scaling(batch_sizes: list[int], device: str, n_repeats: int = 5,
                                  ensemble_dir: Path | None = ENSEMBLE_DIR) -> list[dict]:
    source = BenchmarkBatchSource(device)
    model, proxy = load_trained_single_model(device, log_prefix="[throughput]")
    kij_ann = KijANN().to(device).eval()

    ensemble = None
    if ensemble_dir is not None and ensemble_dir.exists() and any(ensemble_dir.glob("member_*.pt")):
        ensemble = EnsembleNeuralEoS(ensemble_dir=ensemble_dir).to(device)
        print(f"[throughput] loaded K={ensemble.K} ensemble from {ensemble_dir}", file=sys.stderr)
    else:
        print(f"[throughput] no ensemble found at {ensemble_dir} - skipping ensemble timing", file=sys.stderr)

    results = []
    for M in batch_sizes:
        batch = source.sample(M, seed=0)
        t_gnn_pinn, mem_gnn_pinn = _time_it(lambda: _run_gnn_pinn_once(model, proxy, batch), n_repeats, device)
        t_classical, mem_classical = _time_it(lambda: _run_classical_once(model.gnn, kij_ann, batch),
                                               n_repeats, device)
        row = {
            "batch_size": M,
            "gnn_pinn_sec": t_gnn_pinn, "gnn_pinn_pts_per_sec": M / t_gnn_pinn, "gnn_pinn_peak_mem_gb": mem_gnn_pinn,
            "classical_sec": t_classical, "classical_pts_per_sec": M / t_classical,
            "classical_peak_mem_gb": mem_classical,
            "speedup_gnn_pinn_over_classical": t_classical / t_gnn_pinn,
        }
        log_line = (f"[throughput] M={M:>7,d}  GNN-PINN={row['gnn_pinn_pts_per_sec']:>13,.0f} pts/s "
                    f"({mem_gnn_pinn:.2f}GB)  Classical={row['classical_pts_per_sec']:>13,.0f} pts/s "
                    f"({mem_classical:.3f}GB)  speedup(GNN-PINN/Classical)={row['speedup_gnn_pinn_over_classical']:.3f}x")
        if ensemble is not None:
            if M <= ENSEMBLE_MAX_BATCH_SIZE:
                t_ensemble, mem_ensemble = _time_it(lambda: _run_ensemble_once(ensemble, batch), n_repeats, device)
                row["ensemble_k5_chunked"] = False
            else:
                # Real measurement via sequential chunking (not an extrapolation) -
                # see _time_it_chunked docstring.
                t_ensemble, mem_ensemble = _time_it_chunked(
                    lambda b: _run_ensemble_once(ensemble, b), M, ENSEMBLE_MAX_BATCH_SIZE, source,
                    seed_base=1000, device=device, n_repeats=2)
                row["ensemble_k5_chunked"] = True
            row["ensemble_k5_sec"] = t_ensemble
            row["ensemble_k5_pts_per_sec"] = M / t_ensemble
            row["ensemble_k5_peak_mem_gb"] = mem_ensemble
            row["ensemble_k5_over_gnn_pinn_slowdown"] = t_ensemble / t_gnn_pinn
            chunk_note = " [chunked]" if row["ensemble_k5_chunked"] else ""
            log_line += (f"  Ensemble(K=5)={row['ensemble_k5_pts_per_sec']:>13,.0f} pts/s "
                         f"({mem_ensemble:.2f}GB){chunk_note}  "
                         f"slowdown(Ensemble/single)={row['ensemble_k5_over_gnn_pinn_slowdown']:.2f}x")
        results.append(row)
        print(log_line, file=sys.stderr)
    return results


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[benchmark_throughput] device={device}", file=sys.stderr)
    batch_sizes = [10, 100, 1_000, 10_000, 100_000] if device == "cuda" else [10, 100, 1_000, 10_000]

    results = benchmark_throughput_scaling(batch_sizes, device)

    out_path = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "benchmark_throughput.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_keys = list(dict.fromkeys(k for r in results for k in r.keys()))  # union, insertion-ordered
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(results)
    print(f"[benchmark_throughput] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
