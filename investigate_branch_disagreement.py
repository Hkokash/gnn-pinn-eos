"""
Investigation (user-requested): does the ensemble member branch-disagreement
mechanism found by hand for R152a + n-butane at T=313.2K (Section 4.4) hold
for OTHER binary systems in the real experimental dataset, or is it specific
to that one system? Not a manuscript figure - a diagnostic script whose
output is reported directly to the user.

For each of the top-N (fluid_1, fluid_2, T) binary groups by point count,
runs each of the K=5 ensemble members' own proxy + one-step Newton
correction on the liquid-branch query (T_r_L, P_exp, x) and reports the
per-member corrected v_r. A system shows the same qualitative pattern as
R152a+n-butane if members split into two or more clearly separated v_r
regimes (e.g. some members converge dense/liquid-like v_r<~3, others
dilute/vapor-like v_r>~5) rather than all agreeing to within a small
relative spread.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from flash_proxy import solve_volume_1step  # noqa: E402


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = ExperimentalVLEDataset()

    mask = ~dataset.is_pure
    f1 = dataset.fluid_1[mask]
    f2 = dataset.fluid_2[mask]
    T = np.round(dataset.T[mask], 1)
    groups: dict[tuple, int] = {}
    for a, b, t in zip(f1, f2, T):
        groups[(a, b, t)] = groups.get((a, b, t), 0) + 1
    ranked = sorted(groups.items(), key=lambda kv: -kv[1])[:8]

    ensemble = EnsembleNeuralEoS().to(device)

    for (fluid_1, fluid_2, target_T), n_expected in ranked:
        sel = (~dataset.is_pure) & (dataset.fluid_1 == fluid_1) & (dataset.fluid_2 == fluid_2) \
            & (np.round(dataset.T, 1) == target_T)
        idx = np.where(sel)[0]
        subset = Subset(dataset, idx.tolist())
        loader = DataLoader(subset, batch_size=64, shuffle=False, collate_fn=collate_experimental)

        per_member_vr = [[] for _ in range(ensemble.K)]
        x1_all = []
        for batch in loader:
            T_r_L = batch["T_r_L"].to(device)
            T_c_mix_x = batch["T_c_mix_x"].to(device)
            v_c_mix_x = batch["v_c_mix_x"].to(device)
            P_exp = batch["P_exp"].to(device)
            x = batch["x"].to(device)
            g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)
            x1_all.append(x[:, 0].detach().cpu().numpy())

            embeds = ensemble.embed(g1, g2)
            log_P = torch.log(P_exp.clamp(min=1.0))
            for k, (model, proxy, e) in enumerate(zip(ensemble.models, ensemble.proxies, embeds)):
                v_r_0, _ = proxy(T_r_L, log_P, x, e["h_1"], e["h_2"])
                v_r_1 = solve_volume_1step(model.eos, T_r_L, P_exp, x, e["h_1"], e["h_2"], e["k_12"],
                                            T_c_mix_x, v_c_mix_x, v_r_0)
                per_member_vr[k].append(v_r_1.detach().cpu().numpy().ravel())

        x1_all = np.concatenate(x1_all)
        vr_stack = np.stack([np.concatenate(v) for v in per_member_vr], axis=0)  # (K, n_points)

        # Classify each member, at each point, as "dense" (v_r<3) or
        # "dilute" (v_r>=3) - the same rough liquid/vapor split used
        # elsewhere in this project (proxy_branch_loss's v_r<1 threshold
        # is stricter; 3 is used here only as a descriptive regime
        # boundary for this diagnostic, not a physical claim).
        is_dilute = vr_stack >= 3.0
        frac_dilute_per_point = is_dilute.mean(axis=0)  # fraction of members "dilute" at each point
        # A point shows genuine bifurcation if some (not 0, not all) members disagree.
        bifurcating = (frac_dilute_per_point > 0) & (frac_dilute_per_point < 1)
        n_points = vr_stack.shape[1]
        n_bifurcating = int(bifurcating.sum())

        vr_min = vr_stack.min(axis=0)
        vr_max = vr_stack.max(axis=0)
        ratio = vr_max / np.clip(vr_min, 1e-8, None)
        median_ratio = float(np.median(ratio))

        print(f"{fluid_1}+{fluid_2} @ T={target_T}K: n={n_points} (expected {n_expected}), "
              f"bifurcating points={n_bifurcating}/{n_points} "
              f"({100*n_bifurcating/n_points:.0f}%), median max/min v_r ratio across members={median_ratio:.2f}",
              file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
