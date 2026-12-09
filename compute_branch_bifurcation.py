"""
Full-dataset liquid/vapor branch-bifurcation rate for a K=5 ensemble.

Generalizes investigate_branch_disagreement.py's per-member proxy +
one-step Newton correction check (same solve_volume_1step call) from
that script's top-8-binary-group diagnostic to ALL 900 real
experimental points, separately for the liquid-branch query (T_r_L, x)
and the vapor-branch query (T_r_V, y).

Bifurcation criterion CONFIRMED against decisions.log (2026-07-18 entry
citing "fraction still exceeding ratio>2") and reproduced exactly
against the production ensemble before use here (median ratios 3.35/3.22
matched the manuscript's reported 3.35 on the first try, but the
"some-but-not-all-members-dilute" criterion from
investigate_branch_disagreement.py gave 0.4%/0.2% bifurcating, not the
manuscript's 79.2%/99.9% - the actual published metric is instead the
fraction of points whose per-point max/min v_r ratio across members
exceeds 2, which reproduces 79.2%/99.9% exactly): a point "bifurcates"
if max(v_r across members)/min(v_r across members) > 2. Written as a
standalone, --ensemble-dir-parameterized script so the same measurement
can be run against independent reproducibility ensembles, not just the
production one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import ENSEMBLE_DIR, EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from flash_proxy import solve_volume_1step  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402

RATIO_THRESHOLD = 2.0


def branch_bifurcation_rate(ensemble: EnsembleNeuralEoS, loader: DataLoader, device: str,
                             branch: str) -> dict:
    per_member_vr = [[] for _ in range(ensemble.K)]
    for batch in loader:
        if branch == "liquid":
            T_r, T_c_mix, v_c_mix, z = batch["T_r_L"], batch["T_c_mix_x"], batch["v_c_mix_x"], batch["x"]
        else:
            T_r, T_c_mix, v_c_mix, z = batch["T_r_V"], batch["T_c_mix_y"], batch["v_c_mix_y"], batch["y"]
        T_r, T_c_mix, v_c_mix, z = T_r.to(device), T_c_mix.to(device), v_c_mix.to(device), z.to(device)
        P_exp = batch["P_exp"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)

        embeds = ensemble.embed(g1, g2)
        log_P = torch.log(P_exp.clamp(min=1.0))
        for k, (model, proxy, e) in enumerate(zip(ensemble.models, ensemble.proxies, embeds)):
            # proxy returns (v_r_L_guess, v_r_V_guess) - the liquid-branch query
            # needs the first element, the vapor-branch query the second (see
            # make_diagnostic_figures.compute_per_point's identical L/V split).
            if branch == "liquid":
                v_r_0, _ = proxy(T_r, log_P, z, e["h_1"], e["h_2"])
            else:
                _, v_r_0 = proxy(T_r, log_P, z, e["h_1"], e["h_2"])
            v_r_1 = solve_volume_1step(model.eos, T_r, P_exp, z, e["h_1"], e["h_2"], e["k_12"],
                                        T_c_mix, v_c_mix, v_r_0)
            per_member_vr[k].append(v_r_1.detach().cpu().numpy().ravel())

    vr_stack = np.stack([np.concatenate(v) for v in per_member_vr], axis=0)  # (K, n_points)
    vr_min = vr_stack.min(axis=0)
    vr_max = vr_stack.max(axis=0)
    ratio = vr_max / np.clip(vr_min, 1e-8, None)
    median_ratio = float(np.median(ratio))

    n_points = vr_stack.shape[1]
    bifurcating = ratio > RATIO_THRESHOLD
    n_bifurcating = int(bifurcating.sum())

    return {
        "branch": branch, "n_points": n_points, "n_bifurcating": n_bifurcating,
        "pct_bifurcating": 100.0 * n_bifurcating / n_points, "median_max_min_ratio": median_ratio,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble-dir", type=str, default=str(ENSEMBLE_DIR))
    parser.add_argument("--out", type=str,
                         default=str(Path(__file__).resolve().parents[2] / "03-computation" / "results"
                                     / "branch_bifurcation.json"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # DATA-LEAKAGE FIX (peer_review_report.md 2.1): evaluate only on the
    # fixed, held-out test split - see held_out_split.py.
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_experimental)
    ensemble = EnsembleNeuralEoS(ensemble_dir=Path(args.ensemble_dir)).to(device)
    print(f"[branch_bifurcation] loaded K={ensemble.K} ensemble from {args.ensemble_dir}", file=sys.stderr)

    results = {b: branch_bifurcation_rate(ensemble, loader, device, b) for b in ("liquid", "vapor")}
    for b, r in results.items():
        print(f"[branch_bifurcation] {b}: {r['n_bifurcating']}/{r['n_points']} "
              f"({r['pct_bifurcating']:.1f}%), median max/min v_r ratio={r['median_max_min_ratio']:.2f}",
              file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[branch_bifurcation] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
