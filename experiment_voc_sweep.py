"""
Phase 3 experiment (VOC, user-authorized overnight run, 2026-07-25):
cheap single-model sweep of the Volume-Ordering Constraint's delta_v
before committing ~8h of GPU time to a full K=5 ensemble. Each variant
retrains ONLY Stage 2 (GNN frozen, ~2.5-3 min for 100 epochs) starting
from the already-converged production stage1_pretrain_best.pt/
proxy_best.pt checkpoints - this is NOT a full independent training run
(no new Stage 1 pretraining, no new bootstrap), so it cannot substitute
for the full-ensemble multi-seed verification a real adoption decision
would need. Its only purpose is a fast, cheap first filter: does VOC
even move the needle on the SINGLE model it's most directly diagnosable
on, without wrecking isofugacity/accuracy, before spending 8h on one
full ensemble.

Metric: "ordering violation rate" = fraction of the 900 real points
where the trained single model's own v_r_V1 <= v_r_L1 (a physically
impossible ordering away from the critical point) - this is exactly
what VOC targets, and is empirically measured (not assumed): the
production single model's baseline violation rate is checked here too,
before any variant is trained.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from flash_proxy import DirectVolumeProxy, solve_volume_1step, solve_volume_nstep  # noqa: E402
from losses import masked_isofugacity_loss  # noqa: E402
from train_stage1 import ModelBundle  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "models"
OUT_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "voc_sweep"
PYTHON = sys.executable


def evaluate_single_model(checkpoint_path: Path, device: str) -> dict:
    dataset = ExperimentalVLEDataset()
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_experimental)
    model = ModelBundle().to(device).eval()
    proxy = DirectVolumeProxy().to(device).eval()
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    proxy.load_state_dict(ckpt["proxy"])

    gaps, isofug, pressure_err = [], [], []
    for batch in loader:
        T_r_L, T_r_V = batch["T_r_L"].to(device), batch["T_r_V"].to(device)
        T_c_mix_x, T_c_mix_y = batch["T_c_mix_x"].to(device), batch["T_c_mix_y"].to(device)
        v_c_mix_x, v_c_mix_y = batch["v_c_mix_x"].to(device), batch["v_c_mix_y"].to(device)
        P_exp = batch["P_exp"].to(device)
        x, y = batch["x"].to(device), batch["y"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)

        h_1 = model.gnn(g1.x, g1.edge_index, g1.edge_attr, g1.batch)
        h_2 = model.gnn(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
        k_12 = model.gsml(h_1, h_2)
        log_P = torch.log(P_exp.clamp(min=1.0))
        v_r_L0, _ = proxy(T_r_L, log_P, x, h_1, h_2)
        _, v_r_V0 = proxy(T_r_V, log_P, y, h_1, h_2)
        # 1-step values: what the training loss itself sees/penalizes -
        # used ONLY for the ordering-violation check (must match the
        # training-time semantics of volume_ordering_loss).
        v_r_L1_1step = solve_volume_1step(model.eos, T_r_L, P_exp, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x, v_r_L0)
        v_r_V1_1step = solve_volume_1step(model.eos, T_r_V, P_exp, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y, v_r_V0)
        gaps.append((v_r_V1_1step - v_r_L1_1step).detach().cpu().numpy().ravel())

        # 10-step values: the PRODUCTION EVALUATION protocol used
        # everywhere else in this project (benchmark_pareto.py,
        # make_diagnostic_figures.py, compute_branch_bifurcation.py's
        # sibling scripts) - a 1-step-only eval is known to be far less
        # accurate (median error ~194% historically) and is NOT what the
        # manuscript's headline numbers use, so accuracy/isofugacity
        # here must use n_steps=10 to be comparable to every other
        # number in this project.
        v_r_L1 = solve_volume_nstep(model.eos, T_r_L, P_exp, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x, v_r_L0, n_steps=10)
        v_r_V1 = solve_volume_nstep(model.eos, T_r_V, P_exp, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y, v_r_V0, n_steps=10)

        out_L = model.eos.forward_properties(T_r_L, v_r_L1, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x)
        out_V = model.eos.forward_properties(T_r_V, v_r_V1, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y)
        r = masked_isofugacity_loss(out_L["ln_phi"], out_V["ln_phi"], x, y, huber_delta=1e9)
        isofug.append(r.item())
        P_hat = out_L["P"].detach().cpu().numpy().ravel()
        P_exp_np = P_exp.detach().cpu().numpy().ravel()
        pressure_err.append(np.abs(P_hat - P_exp_np) / np.clip(np.abs(P_exp_np), 1e-12, None))

    gaps = np.concatenate(gaps)
    err = np.concatenate(pressure_err)
    return {
        "ordering_violation_pct": float(100.0 * np.mean(gaps <= 0)),
        "median_gap": float(np.median(gaps)),
        "isofugacity_residual_mean_proxy": float(np.mean(isofug)),  # per-batch already-huber-averaged; directional only
        "within_5pct": float(100.0 * np.mean(err < 0.05)),
        "catastrophic_tail_pct": float(100.0 * np.mean(err > 10)),
        "median_pct_error": float(100.0 * np.median(err)),
    }


def train_variant(label: str, w_order: float, delta_v: float, w_branch_vapor: float = 0.0) -> Path:
    ckpt_path = OUT_DIR / f"{label}.pt"
    cmd = [PYTHON, "train_stage2.py", "--checkpoint", str(ckpt_path),
           "--w-order", str(w_order), "--delta-v", str(delta_v),
           "--w-branch-vapor", str(w_branch_vapor), "--w-branch-vapor-proxy", str(w_branch_vapor)]
    print(f"[voc_sweep] training {label}: w_order={w_order} delta_v={delta_v} w_branch_vapor={w_branch_vapor}",
          file=sys.stderr)
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=str(SRC_DIR))
    print(f"[voc_sweep] {label} trained in {time.time()-t0:.0f}s", file=sys.stderr)
    return ckpt_path


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {}

    print("[voc_sweep] evaluating PRODUCTION single model baseline (no retrain) ...", file=sys.stderr)
    baseline_ckpt = MODELS_DIR / "stage2_finetune_best.pt"
    results["baseline_production"] = evaluate_single_model(baseline_ckpt, device)
    print(f"[voc_sweep] baseline_production: {results['baseline_production']}", file=sys.stderr)

    variants = [
        ("stage2_reretrain_no_voc", 0.0, 1.5, 0.0),   # sanity: does a bare Stage-2 reretrain (no VOC) match baseline?
        ("voc_delta0.1", 1.0, 0.1, 0.0),
        ("voc_delta0.5", 1.0, 0.5, 0.0),
        ("voc_delta1.5", 1.0, 1.5, 0.0),               # Gemini's proposed value
        ("voc_delta0.1_plus_vaporfix", 1.0, 0.1, 1.0),  # VOC + the earlier vapor threshold, combined
    ]
    for label, w_order, delta_v, w_branch_vapor in variants:
        ckpt_path = train_variant(label, w_order, delta_v, w_branch_vapor)
        results[label] = evaluate_single_model(ckpt_path, device)
        print(f"[voc_sweep] {label}: {results[label]}", file=sys.stderr)
        with open(OUT_DIR / "sweep_results.json", "w") as f:
            json.dump(results, f, indent=2)

    print(f"[voc_sweep] DONE - wrote {OUT_DIR / 'sweep_results.json'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
