"""
Review response, Step 1 (solver robustness, no retraining): instead of a
single starting guess, runs the ALREADY-VALIDATED bubble_point_solve_learned
from 5 independent, FIXED, generic starting pressures (same grid for every
point regardless of that point's true experimental pressure - so there is
no way for this to "cheat" toward the known answer) x all 5 ensemble
members = 25 independent candidate solutions per point. Pools them and
keeps only the value where a genuine MAJORITY of independent attempts
agree with EACH OTHER (not with P_exp) - exactly the standard multi-start/
stability-check practice real flash codes use to avoid reporting a
spurious root. P_exp is used only afterward, to score the already-selected
robust answer - never to pick which candidate is "right".

If no majority cluster exists for a point, it is honestly flagged as
"no robust solution found" rather than silently reported.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
# see run_real_flash_on_heldout.py's matching comment: pin single-threaded
# so results are reproducible (the escape-jump mechanism in
# bubble_point_solve_learned chaotically amplifies ordinary multi-threaded
# BLAS nondeterminism into different per-run answers otherwise).
torch.set_num_threads(1)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from real_flash_solver import bubble_point_solve_learned  # noqa: E402
from train_stage1 import ModelBundle, MODELS_DIR  # noqa: E402

OUT_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "multistart_flash_heldout.csv"

# fixed, generic log-spaced starting pressures - identical grid for every
# point, independent of that point's own P_exp
START_PRESSURES_PA = [1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7]
CLUSTER_REL_TOL = 0.02  # 2% - candidates within this of each other cluster together


def cluster_and_pick(candidates: np.ndarray) -> tuple[float, float, bool]:
    """candidates: 1D array of converged P values (one point, all starts x
    all members pooled). Returns (robust_P, agreement_fraction, found).
    Clusters in log-space via sorted-array scan (longest run of
    consecutive log-gaps below the tolerance), takes the median of the
    largest cluster."""
    finite = candidates[np.isfinite(candidates) & (candidates > 0)]
    if len(finite) == 0:
        return float("nan"), 0.0, False
    log_sorted = np.sort(np.log10(finite))
    gaps = np.diff(log_sorted)
    gap_tol = np.log10(1.0 + CLUSTER_REL_TOL)
    # find longest run of consecutive points all within gap_tol of their neighbor
    best_start, best_len = 0, 1
    cur_start, cur_len = 0, 1
    for i, g in enumerate(gaps):
        if g <= gap_tol:
            cur_len += 1
        else:
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
            cur_start, cur_len = i + 1, 1
    if cur_len > best_len:
        best_len, best_start = cur_len, cur_start
    cluster = 10 ** log_sorted[best_start: best_start + best_len]
    agreement_frac = best_len / len(candidates)
    found = agreement_frac >= 0.5  # genuine majority of ALL attempts (incl. non-finite)
    return float(np.median(cluster)), agreement_frac, found


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble-dir", type=str, default=None)
    parser.add_argument("--out-csv", type=str, default=str(OUT_CSV))
    args = parser.parse_args()

    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_experimental)
    ensemble = EnsembleNeuralEoS(ensemble_dir=Path(args.ensemble_dir)) if args.ensemble_dir else EnsembleNeuralEoS()
    out_csv = Path(args.out_csv)

    # per-point storage: list of all (start x member) candidate P values
    all_candidates: list[list[float]] = [[] for _ in range(len(dataset))]
    fluid_names = list(dataset.fluid_1)
    is_pure_list = list(dataset.is_pure)
    P_exp_list = list(dataset.P)
    y_exp1_list = list(dataset.y1)

    t0 = time.time()
    for start_idx, P_start in enumerate(START_PRESSURES_PA):
        idx = 0
        for batch in loader:
            bsz = batch["x"].shape[0]
            is_pure = dataset.is_pure[idx: idx + bsz]
            T = batch["T_r_L"] * batch["T_c_mix_x"]
            Tc1 = batch["Tc"][:, 0:1]; Tc2 = batch["Tc"][:, 1:2]
            x = batch["x"]
            g1, g2 = batch["batch_g1"], batch["batch_g2"]
            is_pure_t = torch.tensor(is_pure, dtype=torch.bool).unsqueeze(1)

            fluid_2_lookup = np.where(is_pure, dataset.fluid_1[idx: idx + bsz], dataset.fluid_2[idx: idx + bsz])
            Vc1 = torch.tensor([dataset.fluid_meta[f]["Vc"] for f in dataset.fluid_1[idx: idx + bsz]],
                                dtype=torch.float32).unsqueeze(1)
            Vc2 = torch.tensor([dataset.fluid_meta[f]["Vc"] for f in fluid_2_lookup], dtype=torch.float32).unsqueeze(1)

            P_init = torch.full((bsz, 1), float(P_start))
            y_init = x.clone()  # generic, neutral - not derived from y_exp

            embeds = ensemble.embed(g1, g2)
            for model, proxy, e in zip(ensemble.models, ensemble.proxies, embeds):
                result = bubble_point_solve_learned(
                    model.eos, proxy, T, x, e["h_1"], e["h_2"], e["k_12"],
                    Tc1, Tc2, Vc1, Vc2, is_pure_t, P_init, y_init,
                    n_outer=60, tol=1e-6, n_newton_steps=10,
                )
                P_result = result["P"].squeeze(1).tolist()
                for i in range(bsz):
                    all_candidates[idx + i].append(P_result[i])
            idx += bsz
        print(f"  start {start_idx+1}/{len(START_PRESSURES_PA)} (P_init={P_start:.0e} Pa) done, "
              f"elapsed {time.time()-t0:.0f}s")

    rows = []
    for i in range(len(dataset)):
        cands = np.array(all_candidates[i])
        robust_P, agreement_frac, found = cluster_and_pick(cands)
        P_exp_i = P_exp_list[i]
        rows.append({
            "fluid": fluid_names[i], "is_pure": bool(is_pure_list[i]),
            "P_exp": P_exp_i, "n_candidates": len(cands),
            "robust_P": robust_P, "agreement_frac": agreement_frac, "robust_found": found,
            "P_rel_err": abs(robust_P - P_exp_i) / P_exp_i if (found and P_exp_i != 0) else float("nan"),
        })

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out_csv} ({len(rows)} rows)")

    found_mask = np.array([r["robust_found"] for r in rows])
    print(f"\nRobust (majority-agreeing) solution found: {found_mask.sum()}/{len(rows)} "
          f"({100*found_mask.mean():.1f}%)")
    if found_mask.sum() > 0:
        rel_err = np.array([r["P_rel_err"] for r in rows if r["robust_found"]])
        print(f"Of those: median rel. error = {100*np.median(rel_err):.1f}%, "
              f"within 5% = {100*np.mean(rel_err < 0.05):.1f}%")

    is_pure_arr = np.array([r["is_pure"] for r in rows])
    for label, mask in (("pure", is_pure_arr), ("mixture", ~is_pure_arr)):
        sub_found = found_mask & mask
        print(f"\n[{label}] robust solution found: {sub_found.sum()}/{mask.sum()} ({100*sub_found.sum()/mask.sum():.1f}%)")
        if sub_found.sum() > 0:
            rel_err = np.array([rows[i]["P_rel_err"] for i in range(len(rows)) if sub_found[i]])
            print(f"[{label}] of those: median rel. error = {100*np.median(rel_err):.1f}%, "
                  f"within 5% = {100*np.mean(rel_err < 0.05):.1f}%")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
