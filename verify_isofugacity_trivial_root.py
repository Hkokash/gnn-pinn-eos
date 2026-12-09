"""
Review response verification (FPE round 1, Reviewer #2 M2): tests the
"trivial solution" hypothesis directly against real held-out data and the
already-trained checkpoints (no retraining) - does the liquid-branch
volume solve land on the same root as the vapor-branch solve for the
points reporting machine-precision isofugacity residuals?

Clones the exact evaluation pipeline of make_diagnostic_figures.py
(same checkpoints, same held-out split, same solve_volume_nstep call),
but additionally records v_r_L and v_r_V (both single-model and
ensemble-mean) per point instead of discarding them, and reports how
closely the liquid and vapor volume solves coincide.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from flash_proxy import DirectVolumeProxy, solve_volume_nstep  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from losses import masked_isofugacity_loss  # noqa: E402
from train_stage1 import ModelBundle, MODELS_DIR  # noqa: E402

OUT_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "isofugacity_root_check.csv"


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_experimental)

    model = ModelBundle().to(device).eval()
    proxy = DirectVolumeProxy().to(device).eval()
    ckpt = torch.load(MODELS_DIR / "stage2_finetune_best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    proxy.load_state_dict(ckpt["proxy"])

    ensemble = EnsembleNeuralEoS().to(device)

    rows = []
    idx = 0
    for batch in loader:
        bsz = batch["x"].shape[0]
        fluids = dataset.fluid_1[idx: idx + bsz]
        idx += bsz

        T_r_L = batch["T_r_L"].to(device); T_r_V = batch["T_r_V"].to(device)
        T_c_mix_x = batch["T_c_mix_x"].to(device); T_c_mix_y = batch["T_c_mix_y"].to(device)
        v_c_mix_x = batch["v_c_mix_x"].to(device); v_c_mix_y = batch["v_c_mix_y"].to(device)
        P_exp = batch["P_exp"].to(device)
        x = batch["x"].to(device); y = batch["y"].to(device)
        g1, g2 = batch["batch_g1"].to(device), batch["batch_g2"].to(device)

        h_1 = model.gnn(g1.x, g1.edge_index, g1.edge_attr, g1.batch)
        h_2 = model.gnn(g2.x, g2.edge_index, g2.edge_attr, g2.batch)
        k_12 = model.gsml(h_1, h_2)
        log_P = torch.log(P_exp.clamp(min=1.0))
        v_r_L0, _ = proxy(T_r_L, log_P, x, h_1, h_2)
        _, v_r_V0 = proxy(T_r_V, log_P, y, h_1, h_2)
        v_r_L1 = solve_volume_nstep(model.eos, T_r_L, P_exp, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x, v_r_L0, n_steps=10)
        v_r_V1 = solve_volume_nstep(model.eos, T_r_V, P_exp, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y, v_r_V0, n_steps=10)
        out_L_single = model.eos.forward_properties(T_r_L, v_r_L1, x, h_1, h_2, k_12, T_c_mix_x, v_c_mix_x)
        out_V_single = model.eos.forward_properties(T_r_V, v_r_V1, y, h_1, h_2, k_12, T_c_mix_y, v_c_mix_y)

        out_L_ens = ensemble.forward_at_experimental_point(T_r_L, P_exp, x, g1, g2, T_c_mix_x, v_c_mix_x)
        out_V_ens = ensemble.forward_at_experimental_point(T_r_V, P_exp, y, g1, g2, T_c_mix_y, v_c_mix_y)

        for i in range(bsz):
            r_single = masked_isofugacity_loss(out_L_single["ln_phi"][i:i + 1], out_V_single["ln_phi"][i:i + 1],
                                                x[i:i + 1], y[i:i + 1]).item()
            r_ens = masked_isofugacity_loss(out_L_ens["ln_phi_mean"][i:i + 1], out_V_ens["ln_phi_mean"][i:i + 1],
                                             x[i:i + 1], y[i:i + 1]).item()
            is_pure = bool((x[i, 0] > 0.9999).item())
            rows.append({
                "fluid": fluids[i],
                "is_pure": is_pure,
                "isofugacity_residual_single": r_single,
                "isofugacity_residual_ensemble": r_ens,
                "v_r_L_single": v_r_L1[i].item(), "v_r_V_single": v_r_V1[i].item(),
                "v_r_L_ens_mean": out_L_ens["v_r_mean"][i].item(), "v_r_V_ens_mean": out_V_ens["v_r_mean"][i].item(),
                "v_r_L_ens_std": out_L_ens["v_r_std"][i].item(), "v_r_V_ens_std": out_V_ens["v_r_std"][i].item(),
            })

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT_CSV} ({len(rows)} rows)")

    # ---- analysis ----
    resid_single = np.array([r["isofugacity_residual_single"] for r in rows])
    v_r_L = np.array([r["v_r_L_single"] for r in rows])
    v_r_V = np.array([r["v_r_V_single"] for r in rows])
    rel_diff = np.abs(v_r_L - v_r_V) / np.minimum(v_r_L, v_r_V)
    is_pure = np.array([r["is_pure"] for r in rows])

    print(f"\nTotal points: {len(rows)}  (pure: {int(is_pure.sum())}, mixture: {int((~is_pure).sum())})")
    print(f"Points with isofugacity_residual_single < 1e-10: {int((resid_single < 1e-10).sum())}")
    print(f"Points with isofugacity_residual_single < 1e-5:  {int((resid_single < 1e-5).sum())}")

    for thresh in (1e-10, 1e-5):
        mask = resid_single < thresh
        if mask.sum() == 0:
            continue
        print(f"\n-- points with residual < {thresh:.0e} (n={int(mask.sum())}) --")
        print(f"   median relative |v_r_L - v_r_V| / min(v_r_L,v_r_V): {np.median(rel_diff[mask]):.6e}")
        print(f"   max   relative |v_r_L - v_r_V| / min(v_r_L,v_r_V): {np.max(rel_diff[mask]):.6e}")
        print(f"   fraction of these with rel. volume diff < 1e-6:    {np.mean(rel_diff[mask] < 1e-6):.4f}")
        print(f"   fraction of these with rel. volume diff < 1e-3:    {np.mean(rel_diff[mask] < 1e-3):.4f}")

    print(f"\n-- all points (n={len(rows)}) --")
    print(f"   median relative |v_r_L - v_r_V|: {np.median(rel_diff):.6e}")
    print(f"   correlation(isofugacity_residual_single, rel_volume_diff): "
          f"{np.corrcoef(np.log10(resid_single.clip(min=1e-300)), np.log10(rel_diff.clip(min=1e-300)))[0, 1]:.4f}")

    print(f"\n-- pure-fluid points only (n={int(is_pure.sum())}) --")
    if is_pure.sum() > 0:
        print(f"   median relative |v_r_L - v_r_V|: {np.median(rel_diff[is_pure]):.6e}")
        print(f"   fraction with rel. volume diff < 1e-6: {np.mean(rel_diff[is_pure] < 1e-6):.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
