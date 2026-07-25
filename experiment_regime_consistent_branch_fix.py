"""
Phase 2 experiment 1 (branch-bifurcation fix, user-requested Q1 push):
tests an INFERENCE-TIME-ONLY fix, requiring no retraining, against all 4
already-trained ensembles from the Phase 1 reproducibility run.

Hypothesis: bifurcation isn't members disagreeing about which branch is
physically stable (the classical baseline never asks that question either
- pr_baseline.solve_cubic_volume_roots_classical just takes Z_min for the
liquid query and Z_max for the vapor query, by construction, since the
query itself already specifies which phase is wanted). It's that each
member's one-shot Newton correction starts from a single proxy-guessed
v_r and a Newton step doesn't jump far from where it starts, so a member
whose proxy guess for a LIQUID query happens to land in the dilute regime
just stays there. This mirrors the classical solver's OWN convention:
after the normal correction, any point whose result lands on the wrong
side of the regime threshold for its query type (liquid query -> dense
v_r < 3.0 expected; vapor query -> dilute v_r >= 3.0 expected - the same
threshold used throughout this project, e.g.
investigate_branch_disagreement.py) is re-solved from a fixed,
regime-appropriate seed instead of the proxy's guess.

This is deliberately NOT the anchor loss approach already tried and
reverted (which pulled members toward the single model's value during
TRAINING and regressed real accuracy 7.55%->88.1% median error). This is
an inference-time-only regime correction, testable in minutes against
checkpoints that already exist - if it doesn't help or hurts accuracy,
nothing about the trained models needs to change and this is simply
reported as a negative result, same as the anchor loss.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from flash_proxy import solve_volume_nstep  # noqa: E402
from losses import masked_isofugacity_loss  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "models"
OUT_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "multiseed"

REGIME_THRESHOLD = 3.0
FALLBACK_DENSE = 0.3
FALLBACK_DILUTE = 10.0
RATIO_THRESHOLD = 2.0


def regime_consistent_vr(model, proxy, T_r, P_exp, z, h_1, h_2, k_12, T_c_mix, v_c_mix,
                          branch: str, n_steps: int = 10) -> torch.Tensor:
    log_P = torch.log(P_exp.clamp(min=1.0))
    if branch == "liquid":
        v_r_0, _ = proxy(T_r, log_P, z, h_1, h_2)
    else:
        _, v_r_0 = proxy(T_r, log_P, z, h_1, h_2)
    v_r_1 = solve_volume_nstep(model.eos, T_r, P_exp, z, h_1, h_2, k_12, T_c_mix, v_c_mix, v_r_0, n_steps=n_steps)

    wrong_side = (v_r_1 >= REGIME_THRESHOLD) if branch == "liquid" else (v_r_1 < REGIME_THRESHOLD)
    if wrong_side.any():
        fallback_val = FALLBACK_DENSE if branch == "liquid" else FALLBACK_DILUTE
        v_r_fallback_0 = torch.full_like(v_r_0, fallback_val)
        v_r_fallback_1 = solve_volume_nstep(model.eos, T_r, P_exp, z, h_1, h_2, k_12, T_c_mix, v_c_mix,
                                             v_r_fallback_0, n_steps=n_steps)
        v_r_1 = torch.where(wrong_side, v_r_fallback_1, v_r_1)
    return v_r_1


def evaluate_seed(seed_base: int, ensemble_dir: Path, device: str) -> dict:
    dataset = ExperimentalVLEDataset()
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_experimental)
    ensemble = EnsembleNeuralEoS(ensemble_dir=ensemble_dir).to(device)

    per_member_vr_L = [[] for _ in range(ensemble.K)]
    per_member_vr_V = [[] for _ in range(ensemble.K)]
    isofug_resid, pressure_err = [], []

    for batch in loader:
        T_r_L, T_r_V = batch["T_r_L"].to(device), batch["T_r_V"].to(device)
        T_c_mix_x, T_c_mix_y = batch["T_c_mix_x"].to(device), batch["T_c_mix_y"].to(device)
        v_c_mix_x, v_c_mix_y = batch["v_c_mix_x"].to(device), batch["v_c_mix_y"].to(device)
        P_exp = batch["P_exp"].to(device)
        x, y = batch["x"].to(device), batch["y"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)

        embeds = ensemble.embed(g1, g2)
        ln_phi_L_l, ln_phi_V_l, P_L_l = [], [], []
        for k, (model, proxy, e) in enumerate(zip(ensemble.models, ensemble.proxies, embeds)):
            v_r_L1 = regime_consistent_vr(model, proxy, T_r_L, P_exp, x, e["h_1"], e["h_2"], e["k_12"],
                                           T_c_mix_x, v_c_mix_x, "liquid")
            v_r_V1 = regime_consistent_vr(model, proxy, T_r_V, P_exp, y, e["h_1"], e["h_2"], e["k_12"],
                                           T_c_mix_y, v_c_mix_y, "vapor")
            per_member_vr_L[k].append(v_r_L1.detach().cpu().numpy().ravel())
            per_member_vr_V[k].append(v_r_V1.detach().cpu().numpy().ravel())

            out_L = model.eos.forward_properties(T_r_L, v_r_L1, x, e["h_1"], e["h_2"], e["k_12"], T_c_mix_x, v_c_mix_x)
            out_V = model.eos.forward_properties(T_r_V, v_r_V1, y, e["h_1"], e["h_2"], e["k_12"], T_c_mix_y, v_c_mix_y)
            ln_phi_L_l.append(out_L["ln_phi"]); ln_phi_V_l.append(out_V["ln_phi"]); P_L_l.append(out_L["P"])

        ln_phi_L_mean = torch.stack(ln_phi_L_l, dim=0).mean(dim=0)
        ln_phi_V_mean = torch.stack(ln_phi_V_l, dim=0).mean(dim=0)
        P_mean = torch.stack(P_L_l, dim=0).mean(dim=0)
        for i in range(x.shape[0]):
            r = masked_isofugacity_loss(ln_phi_L_mean[i:i + 1], ln_phi_V_mean[i:i + 1], x[i:i + 1], y[i:i + 1])
            isofug_resid.append(r.item())
            P_exp_i = P_exp[i].item()
            pressure_err.append(abs(P_mean[i].item() - P_exp_i) / P_exp_i if P_exp_i != 0 else float("nan"))

    def bifurcation_stats(per_member_vr):
        vr_stack = np.stack([np.concatenate(v) for v in per_member_vr], axis=0)
        ratio = vr_stack.max(axis=0) / np.clip(vr_stack.min(axis=0), 1e-8, None)
        return {"pct_bifurcating": float(100.0 * np.mean(ratio > RATIO_THRESHOLD)),
                "median_ratio": float(np.median(ratio))}

    err = np.array(pressure_err)
    return {
        "seed_base": seed_base,
        "liquid_bifurcation_fixed": bifurcation_stats(per_member_vr_L),
        "vapor_bifurcation_fixed": bifurcation_stats(per_member_vr_V),
        "isofugacity_residual_mean_fixed": float(np.mean(isofug_resid)),
        "isofugacity_residual_median_fixed": float(np.median(isofug_resid)),
        "pressure_within_5pct_fixed": float(np.mean(err < 0.05) * 100),
        "pressure_catastrophic_tail_pct_fixed": float(np.mean(err > 10) * 100),
    }


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_dirs = {101: MODELS_DIR / "ensemble", 201: MODELS_DIR / "ensemble_seed201",
                 301: MODELS_DIR / "ensemble_seed301", 401: MODELS_DIR / "ensemble_seed401"}

    results = []
    for seed_base, ensemble_dir in seed_dirs.items():
        print(f"[regime_fix] evaluating seed_base={seed_base} ...", file=sys.stderr)
        r = evaluate_seed(seed_base, ensemble_dir, device)
        results.append(r)
        print(f"[regime_fix] seed={seed_base}: liquid_bifurcation={r['liquid_bifurcation_fixed']['pct_bifurcating']:.1f}% "
              f"vapor_bifurcation={r['vapor_bifurcation_fixed']['pct_bifurcating']:.1f}% "
              f"isofug_mean={r['isofugacity_residual_mean_fixed']:.4f} "
              f"within5%={r['pressure_within_5pct_fixed']:.1f}% "
              f"catastrophic={r['pressure_catastrophic_tail_pct_fixed']:.2f}%", file=sys.stderr)

    out_path = OUT_DIR / "regime_consistent_fix_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[regime_fix] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
