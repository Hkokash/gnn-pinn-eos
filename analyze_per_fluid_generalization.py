"""
Milestone 5: per-held-out-fluid zero-shot generalization breakdown
(manuscript Section 4.3). Not previously computed - benchmark_pareto.py
only reports an aggregate residual across all 900 experimental points.
Groups the SAME ensemble-mean isofugacity residual already validated in
benchmark_pareto.py by which held-out fluid (ExperimentalVLEDataset's
fluid_1 - always the molecularly held-out compound, see
experimental_dataset.py) each point belongs to, reusing
EnsembleNeuralEoS/masked_isofugacity_loss rather than a new metric.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from losses import masked_isofugacity_loss  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "results"


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # DATA-LEAKAGE FIX (peer_review_report.md 2.1): evaluate only on the
    # fixed, held-out test split - see held_out_split.py.
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_experimental)
    ensemble = EnsembleNeuralEoS().to(device)
    print(f"[per-fluid] loaded K={ensemble.K} ensemble", file=sys.stderr)

    per_fluid_residuals: dict[str, list[float]] = defaultdict(list)
    idx = 0
    for batch in loader:
        bsz = batch["x"].shape[0]
        fluid_names = dataset.fluid_1[idx: idx + bsz]
        idx += bsz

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

        for i in range(bsz):
            r = masked_isofugacity_loss(out_L["ln_phi_mean"][i:i + 1], out_V["ln_phi_mean"][i:i + 1],
                                         x[i:i + 1], y[i:i + 1])
            val = r.detach().item()
            per_fluid_residuals[fluid_names[i]].append(val)

    rows = []
    for fluid, vals in sorted(per_fluid_residuals.items()):
        finite = [v for v in vals if v == v and v not in (float("inf"), float("-inf"))]
        mean_val = sum(finite) / len(finite) if finite else float("nan")
        sorted_finite = sorted(finite)
        median_val = sorted_finite[len(sorted_finite) // 2] if sorted_finite else float("nan")
        rows.append({"held_out_fluid": fluid, "n_points": len(vals),
                     "isofugacity_residual_mean": mean_val, "isofugacity_residual_median": median_val})
        print(f"[per-fluid] {fluid:>15s}  n={len(vals):4d}  mean={mean_val:.4e}  median={median_val:.4e}",
              file=sys.stderr)

    out_path = RESULTS_DIR / "per_fluid_generalization.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[per-fluid] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
