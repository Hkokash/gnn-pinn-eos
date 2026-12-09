"""
Diagnostic D (follow-up to Diagnostic C, 2026-10-18): tests directly
whether Stage-2 fine-tuning is what introduces the spurious potential-
shape pathology found in Diagnostics A/B, by re-running Diagnostic A's
extrema count and Diagnostic C's synthetic-PR closed-loop flash against
the STAGE-1-ONLY checkpoint (stage1_pretrain_best.pt + proxy_best.pt,
before any Stage-2 fine-tuning on real data), using the identical fluids,
T_r grid, and protocol already used for the post-Stage-2 ensemble member
(member_0.pt, seed 101) - so the two are directly comparable.

If Stage-1-only is substantially cleaner/more accurate against the
synthetic PR target than the post-Stage-2 model, that is direct evidence
Stage-2 fine-tuning damages the potential's global shape, not just that
it fails to help real-data accuracy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnostic_A_isotherm_topography import find_closest_real_point  # noqa: E402
from diagnostic_C_synthetic_pr_closed_loop import HELDOUT_FLUIDS, TRAINING_FLUIDS, T_R_GRID  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset  # noqa: E402
from flash_proxy import DirectVolumeProxy  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from rdkit_featurizer import molecule_to_graph  # noqa: E402
from real_flash_solver import bubble_point_solve_classical, bubble_point_solve_learned  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
from train_stage1 import ModelBundle, MODELS_DIR  # noqa: E402

torch.set_num_threads(1)
OUT_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "results"


def count_extrema(model, h_1, k_12, T_r, Tc, Vc) -> int:
    v_r_grid = np.logspace(np.log10(0.35), np.log10(100.0), 2000)
    n = len(v_r_grid)
    v_r_t = torch.tensor(v_r_grid, dtype=torch.float32).unsqueeze(1)
    T_r_t = torch.full((n, 1), T_r, dtype=torch.float32)
    z_t = torch.cat([torch.ones(n, 1), torch.zeros(n, 1)], dim=1)
    h1_rep, h2_rep, k12_rep = h_1.repeat(n, 1), h_1.repeat(n, 1), k_12.repeat(n, 1)
    Tc_mix = torch.full((n, 1), Tc, dtype=torch.float32)
    Vc_mix = torch.full((n, 1), Vc, dtype=torch.float32)
    out = model.eos.forward_properties(T_r_t, v_r_t, z_t, h1_rep, h2_rep, k12_rep, Tc_mix, Vc_mix)
    P = out["P"].detach().squeeze(1).numpy()
    return int(len(np.where(np.diff(np.sign(np.diff(P))) != 0)[0]))


def run_synthetic_pr_flash(model, proxy, dataset, fluids, label):
    rows = []
    for fluid in fluids:
        meta = dataset.fluid_meta[fluid]
        Tc, Pc, omega, Vc = meta["Tc"], meta["Pc"], meta["omega"], meta["Vc"]
        g = Batch.from_data_list([molecule_to_graph(meta["smiles"])])
        h_1 = model.gnn(g.x, g.edge_index, g.edge_attr, g.batch)
        k_12 = model.gsml(h_1, h_1)

        for T_r in T_R_GRID:
            T_abs = T_r * Tc
            T_t = torch.tensor([[T_abs]], dtype=torch.float32)
            x_t = torch.tensor([[1.0, 0.0]])
            Tc_t = torch.tensor([[Tc, Tc]], dtype=torch.float32)
            Pc_t = torch.tensor([[Pc, Pc]], dtype=torch.float32)
            omega_t = torch.tensor([[omega, omega]], dtype=torch.float32)
            k_ij_t = torch.zeros(1, 1)
            P_init_classical = torch.tensor([[Pc * 0.3]])

            classical = bubble_point_solve_classical(T_t, x_t, Tc_t, Pc_t, omega_t, k_ij_t,
                                                       P_init=P_init_classical, y_init=x_t.clone())
            P_pr_sat = classical["P"].item()
            if not classical["converged"].item() or P_pr_sat <= 0:
                continue

            Tc1_t = torch.tensor([[Tc]]); Tc2_t = torch.tensor([[Tc]])
            Vc1_t = torch.tensor([[Vc]]); Vc2_t = torch.tensor([[Vc]])
            is_pure_t = torch.tensor([[True]])
            P_init_t = torch.tensor([[P_pr_sat]])

            learned = bubble_point_solve_learned(model.eos, proxy, T_t, x_t, h_1, h_1, k_12,
                                                  Tc1_t, Tc2_t, Vc1_t, Vc2_t, is_pure_t,
                                                  P_init_t, x_t.clone(), n_outer=60, tol=1e-6, n_newton_steps=10)
            P_learned = learned["P"].item()
            rel_err = abs(P_learned - P_pr_sat) / P_pr_sat
            stuck = abs(P_learned - P_pr_sat) < 1e-6 * P_pr_sat and not bool(learned["converged"].item())
            n_ext = count_extrema(model, h_1, k_12, T_r, Tc, Vc)

            rows.append({"checkpoint": label, "fluid": fluid, "T_r": T_r, "P_pr_sat": P_pr_sat,
                         "P_learned": P_learned, "rel_err": rel_err, "stuck_at_init": stuck,
                         "converged": bool(learned["converged"].item()), "n_extrema": n_ext})
            print(f"[{label}] {fluid} Tr={T_r}: rel.err={100*rel_err:.1f}%"
                  f"{' [stuck]' if stuck else (' [converged]' if learned['converged'].item() else '')}"
                  f", extrema_sign_changes={n_ext}")
    return rows


def summarize(rows, label):
    genuine = [r["rel_err"] for r in rows if not r["stuck_at_init"]]
    n_stuck = sum(1 for r in rows if r["stuck_at_init"])
    n_conv = sum(1 for r in rows if r["converged"])
    mean_extrema = np.mean([r["n_extrema"] for r in rows]) if rows else float("nan")
    if genuine:
        genuine = np.array(genuine)
        print(f"\n[{label}] n={len(genuine)} genuine (+{n_stuck} stuck excluded), "
              f"median rel.err={100*np.median(genuine):.1f}%, within 5%={100*np.mean(genuine < 0.05):.1f}%, "
              f"converged={n_conv}/{len(rows)}, mean extrema-sign-changes={mean_extrema:.1f}")


def main() -> int:
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())

    # --- Stage-1-only checkpoint (no Stage-2 fine-tuning at all) ---
    model_s1 = ModelBundle()
    ckpt_s1 = torch.load(str(MODELS_DIR / "stage1_pretrain_best.pt"), map_location="cpu")
    model_s1.load_state_dict(ckpt_s1["model"])
    model_s1.eval()
    proxy_s1 = DirectVolumeProxy()
    ckpt_proxy = torch.load(str(MODELS_DIR / "proxy_best.pt"), map_location="cpu")
    proxy_s1.load_state_dict(ckpt_proxy["proxy"])
    proxy_s1.eval()

    all_fluids = TRAINING_FLUIDS + HELDOUT_FLUIDS
    print("="*70, "\nSTAGE-1-ONLY CHECKPOINT (before any Stage-2 fine-tuning)\n" + "="*70)
    rows_s1 = run_synthetic_pr_flash(model_s1, proxy_s1, dataset, all_fluids, "stage1-only")

    with open(OUT_DIR / "diagnostic_D_results.json", "w") as f:
        json.dump(rows_s1, f, indent=2)

    print("\n" + "="*70 + "\nSUMMARY: STAGE-1-ONLY vs. POST-STAGE-2 (member_0, from Diagnostic C)\n" + "="*70)
    summarize(rows_s1, "stage1-only, all fluids")
    print("[post-stage2, from Diagnostic C] training: n=8 genuine, median=97.0%, within5%=0.0%, converged=0/11")
    print("[post-stage2, from Diagnostic C] held-out: n=22 genuine, median=91.7%, within5%=0.0%, converged=5/24")
    print(f"\nwrote {OUT_DIR / 'diagnostic_D_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
