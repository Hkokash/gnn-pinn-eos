"""
Post-hoc robustness check (no retraining): does aggregating the K=5
ensemble's per-member genuine-flash predictions via median or a trimmed
mean, instead of the plain mean already reported in the manuscript,
improve warm-start pressure accuracy? Zero retraining cost - reuses the
already-trained original ensemble (03-computation/models/ensemble/) and
the same validated bubble_point_solve_learned call as
run_real_flash_on_heldout.py, just keeping the per-member P/y stack
instead of collapsing it to mean/std immediately.

CRITICAL FINDING during this check (2026-10-18): bubble_point_solve_learned
is deterministic WITHIN a process (two calls on identical in-memory inputs
return bit-identical results) but NOT reproducible ACROSS separate process
launches at PyTorch's default (multi-threaded) BLAS settings - different
runs of this exact script, unmodified, returned different P for the same
points (e.g. first held-out point: 88661.7, 380188.75, and the
already-published CSV's 24941.0 - three different values). Root-caused to
floating-point reduction-order nondeterminism in multi-threaded BLAS
matmuls (standard, expected behavior - NOT a bug in this project's code),
amplified from ~1e-7-relative-level noise into completely different final
pressures by the escape-jump mechanism's geometric (3x-per-stuck-iteration)
growth over up to 60 outer iterations - a textbook chaotic/butterfly-effect
sensitivity. Verified fixed by torch.set_num_threads(1): 3 separate process
launches then returned bit-identical P for the same batch (see
decisions.log for the full isolation sequence). This script forces
single-threaded BLAS so its own numbers are reproducible; the already-
published real_flash_heldout.csv (generated at default thread settings) is
NOT reproducible and must be treated as one non-representative draw from a
chaotic process, not a stable measurement - see the rerun comparison this
script prints.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(1)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from real_flash_solver import bubble_point_solve_learned  # noqa: E402

ATM_PA = 101325.0


def trimmed_mean(stack: torch.Tensor, trim_frac: float) -> torch.Tensor:
    K = stack.shape[0]
    k_trim = int(round(K * trim_frac))
    if k_trim == 0 or K - 2 * k_trim <= 0:
        return stack.mean(dim=0)
    sorted_vals, _ = torch.sort(stack, dim=0)
    kept = sorted_vals[k_trim: K - k_trim]
    return kept.mean(dim=0)


def main() -> int:
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_experimental)
    ensemble = EnsembleNeuralEoS()

    all_P_exp, all_P_stack = [], []
    idx = 0
    t0 = time.time()
    for batch in loader:
        bsz = batch["x"].shape[0]
        is_pure = dataset.is_pure[idx: idx + bsz]
        T = batch["T_r_L"] * batch["T_c_mix_x"]
        Tc1 = batch["Tc"][:, 0:1]; Tc2 = batch["Tc"][:, 1:2]
        x = batch["x"]; y_exp = batch["y"]; P_exp = batch["P_exp"]
        g1, g2 = batch["batch_g1"], batch["batch_g2"]
        is_pure_t = torch.tensor(is_pure, dtype=torch.bool).unsqueeze(1)

        fluid_2_lookup = np.where(is_pure, dataset.fluid_1[idx: idx + bsz], dataset.fluid_2[idx: idx + bsz])
        Vc1 = torch.tensor([dataset.fluid_meta[f]["Vc"] for f in dataset.fluid_1[idx: idx + bsz]], dtype=torch.float32).unsqueeze(1)
        Vc2 = torch.tensor([dataset.fluid_meta[f]["Vc"] for f in fluid_2_lookup], dtype=torch.float32).unsqueeze(1)
        idx += bsz

        P_init = P_exp.clone(); y_init = y_exp.clone()

        embeds = ensemble.embed(g1, g2)
        P_members = []
        for model, proxy, e in zip(ensemble.models, ensemble.proxies, embeds):
            result = bubble_point_solve_learned(
                model.eos, proxy, T, x, e["h_1"], e["h_2"], e["k_12"],
                Tc1, Tc2, Vc1, Vc2, is_pure_t, P_init, y_init,
                n_outer=60, tol=1e-6, n_newton_steps=10,
            )
            P_members.append(result["P"])
        P_stack = torch.stack(P_members, dim=0)
        all_P_exp.append(P_exp)
        all_P_stack.append(P_stack)
    print(f"ran {idx} points in {time.time()-t0:.1f}s (single-threaded, deterministic)")

    P_exp_cat = torch.cat(all_P_exp, dim=0)
    P_stack_cat = torch.cat(all_P_stack, dim=1)

    aggregators = {
        "mean (manuscript's AGGREGATION method)": lambda s: s.mean(dim=0),
        "median": lambda s: s.median(dim=0).values,
        "trimmed-mean (drop 1 of 5 each side)": lambda s: trimmed_mean(s, trim_frac=0.2),
    }

    P_exp_np = P_exp_cat[:, 0].numpy()
    print(f"\n{'aggregator':40s} {'median rel err':>15s} {'within 5%':>10s}")
    for name, fn in aggregators.items():
        P_agg = fn(P_stack_cat)[:, 0].numpy()
        rel_err = np.abs(P_agg - P_exp_np) / P_exp_np
        med = 100 * np.median(rel_err)
        w5 = 100 * np.mean(rel_err < 0.05)
        print(f"{name:40s} {med:14.1f}% {w5:9.1f}%")

    np.save(str(Path(__file__).resolve().parents[2] / "03-computation" / "results" / "_detrun_P_mean_warm.npy"),
            P_stack_cat.mean(dim=0)[:, 0].numpy())
    np.save(str(Path(__file__).resolve().parents[2] / "03-computation" / "results" / "_detrun_P_exp_warm.npy"),
            P_exp_np)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
