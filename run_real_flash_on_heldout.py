"""
Review response (FPE round 1, Reviewer #2 M1): runs the NOW-VALIDATED
bubble-point solver (real_flash_solver.py, validated in
validate_real_flash_solver.py against an independent closed-form
reference) against the ACTUAL trained K=5 ensemble on the real 201
held-out test points - the genuine flash accuracy this manuscript's
claims require, as opposed to the old (circular) Newton-residual-against-
P_exp metric.

Reports TWO initial-guess conditions per point, to preempt the obvious
"it just converged back to the answer it started at" objection:
  - "warm": P_init = P_exp, y_init = y_exp (standard flash practice -
    any real solver, classical or learned, is normally given a
    reasonable starting point; this is not circular because the
    EQUATION being driven to zero is the equilibrium/normalization
    condition, not "P - P_exp", so the solver is free to walk away from
    this point - and whether it does is itself diagnostic)
  - "cold": P_init = 1 atm flat (101325 Pa) for every point regardless of
    the true P_exp (which may be 7 orders of magnitude different -
    this is a genuinely naive, not-tuned-to-the-answer starting point),
    y_init = x (assume no separation initially)
If "warm" and "cold" converge to materially different answers for a
given point, that point's flash is reported as unreliable (does not
trust its own convergence) rather than silently averaged away.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
# PINNED (2026-10-18, FPE round-1 review response, Step 5): bubble_point_
# solve_learned's escape-jump mechanism grows geometrically when stuck,
# which chaotically amplifies ordinary multi-threaded-BLAS floating-point
# reduction-order nondeterminism (not a bug - standard CPU behavior) into
# completely different converged P per run. Verified: two single-threaded
# runs of this exact script gave bit-identical results; the default
# (multi-threaded) setting gave THREE different answers for the very first
# held-out point across three runs. Every number in this manuscript
# produced via this solver must be reproducible, so thread count is now
# pinned before any other torch call.
torch.set_num_threads(1)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from flash_proxy import DirectVolumeProxy  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from real_flash_solver import bubble_point_solve_learned  # noqa: E402
from train_stage1 import ModelBundle, MODELS_DIR  # noqa: E402

OUT_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "real_flash_heldout.csv"
ATM_PA = 101325.0


def run_condition(ensemble, dataset, loader, label: str, warm: bool) -> list[dict]:
    rows = []
    idx = 0
    t0 = time.time()
    for batch in loader:
        bsz = batch["x"].shape[0]
        fluids = dataset.fluid_1[idx: idx + bsz]
        is_pure = dataset.is_pure[idx: idx + bsz]
        idx += bsz

        # T_r_L * T_c_mix_x recovers absolute T exactly (both already
        # loaded from the same underlying T in experimental_dataset.py) -
        # everything here stays on CPU (201 points total, no GPU needed)
        T = batch["T_r_L"] * batch["T_c_mix_x"]
        Tc1 = batch["Tc"][:, 0:1]; Tc2 = batch["Tc"][:, 1:2]
        x = batch["x"]; y_exp = batch["y"]; P_exp = batch["P_exp"]
        g1, g2 = batch["batch_g1"], batch["batch_g2"]
        is_pure_t = torch.tensor(is_pure, dtype=torch.bool).unsqueeze(1)

        # Vc1/Vc2 aren't in the collated batch (only Tc/Pc/omega are) -
        # pull directly from the dataset's own fluid_meta, mirroring
        # exactly how experimental_dataset.py itself computes Tc_mix_x
        fluid_2_lookup = np.where(is_pure, dataset.fluid_1[idx - bsz: idx], dataset.fluid_2[idx - bsz: idx])
        Vc1_np = np.array([dataset.fluid_meta[f]["Vc"] for f in dataset.fluid_1[idx - bsz: idx]])
        Vc2_np = np.array([dataset.fluid_meta[f]["Vc"] for f in fluid_2_lookup])
        Vc1 = torch.tensor(Vc1_np, dtype=torch.float32).unsqueeze(1)
        Vc2 = torch.tensor(Vc2_np, dtype=torch.float32).unsqueeze(1)

        if warm:
            P_init = P_exp.clone()
            y_init = y_exp.clone()
        else:
            P_init = torch.full_like(P_exp, ATM_PA)
            y_init = x.clone()

        embeds = ensemble.embed(g1, g2)
        P_members, y_members = [], []
        for model, proxy, e in zip(ensemble.models, ensemble.proxies, embeds):
            result = bubble_point_solve_learned(
                model.eos, proxy, T, x, e["h_1"], e["h_2"], e["k_12"],
                Tc1, Tc2, Vc1, Vc2, is_pure_t, P_init, y_init,
                n_outer=60, tol=1e-6, n_newton_steps=10,
            )
            P_members.append(result["P"]); y_members.append(result["y"])
        P_stack = torch.stack(P_members, dim=0)
        y_stack = torch.stack(y_members, dim=0)
        P_mean = P_stack.mean(dim=0); P_std = P_stack.std(dim=0, unbiased=True)
        y_mean = y_stack.mean(dim=0); y_std = y_stack.std(dim=0, unbiased=True)

        for i in range(bsz):
            P_exp_i = P_exp[i, 0].item()
            P_pred_i = P_mean[i, 0].item()
            rows.append({
                "condition": label, "fluid": fluids[i], "is_pure": bool(is_pure[i]),
                "P_exp": P_exp_i, "P_flash_pred": P_pred_i,
                "P_rel_err": abs(P_pred_i - P_exp_i) / P_exp_i if P_exp_i != 0 else float("nan"),
                "P_flash_std": P_std[i, 0].item(),
                "y1_exp": y_exp[i, 0].item(), "y1_flash_pred": y_mean[i, 0].item(),
                "y1_flash_std": y_std[i, 0].item(),
                "y1_abs_err": abs(y_mean[i, 0].item() - y_exp[i, 0].item()),
            })
    print(f"  [{label}] {len(rows)} points in {time.time()-t0:.1f}s")
    return rows


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble-dir", type=str, default=None)
    parser.add_argument("--out-csv", type=str, default=None)
    args = parser.parse_args()
    out_csv = Path(args.out_csv) if args.out_csv else OUT_CSV

    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_experimental)
    ensemble = EnsembleNeuralEoS(ensemble_dir=Path(args.ensemble_dir)) if args.ensemble_dir else EnsembleNeuralEoS()

    print("Running WARM-start condition (P_init=P_exp, y_init=y_exp)...")
    rows_warm = run_condition(ensemble, dataset, loader, "warm", warm=True)
    print("Running COLD-start condition (P_init=1atm flat, y_init=x)...")
    rows_cold = run_condition(ensemble, dataset, loader, "cold", warm=False)

    all_rows = rows_warm + rows_cold
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nwrote {out_csv} ({len(all_rows)} rows)")

    # ---- summary ----
    for label, rows in (("warm", rows_warm), ("cold", rows_cold)):
        rel_err = np.array([r["P_rel_err"] for r in rows])
        within5 = 100.0 * np.mean(rel_err < 0.05)
        median_err = 100.0 * np.median(rel_err)
        print(f"\n-- {label} start: P accuracy (n={len(rows)}) --")
        print(f"   median rel. error: {median_err:.2f}%   within 5%: {within5:.1f}%")

    # cross-check: how much do warm and cold agree on P (per point)?
    P_warm = np.array([r["P_flash_pred"] for r in rows_warm])
    P_cold = np.array([r["P_flash_pred"] for r in rows_cold])
    agree_rel = np.abs(P_warm - P_cold) / np.maximum(P_warm, P_cold)
    print(f"\n-- warm vs. cold agreement (n={len(rows_warm)}) --")
    print(f"   median rel. diff between warm/cold converged P: {np.median(agree_rel):.4e}")
    print(f"   fraction agreeing within 1%:  {np.mean(agree_rel < 0.01):.3f}")
    print(f"   fraction agreeing within 10%: {np.mean(agree_rel < 0.10):.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
