"""
Diagnostic C (second-opinion consult, 2026-10-18): synthetic PR
closed-loop flash. Runs the EXACT, already-validated genuine flash
solver (real_flash_solver.bubble_point_solve_learned - the same function
behind every headline number in this revision) against the trained
ensemble member (seed 101), but with the GROUND TRUTH replaced by the
classical, closed-form Peng-Robinson saturation pressure
(bubble_point_solve_classical) instead of real experimental data - i.e.
"can the model reproduce the thermodynamics it was pretrained on,"
isolated from any real-data noise or Stage-2 fine-tuning quality issue.

Three conditions, same T_r grid (0.6, 0.7, 0.8, 0.9), compared against
the classical PR saturation pressure at each:
  (a) TRAINING fluids (propane, n-butane, methane, R134a) - tests whether
      the PINN potential itself can support flash calculations on the
      exact distribution it was most heavily trained on.
  (b) HELD-OUT fluids (cyclopentane, neopentane, n-octane, 1-hexene,
      R152a, R1336mzz(Z), R1233zd(E), R236fa) - tests generalization of
      the POTENTIAL to unseen molecular graphs, still against the clean
      synthetic PR target (removes real-data noise as a confound).
  (c) (already measured, not rerun here) HELD-OUT fluids against REAL
      experimental data - baseline number already on record: 57.4%
      median, 1.5% within 5% (warm start).
Comparing (a) vs (b) isolates whether the failure is GNN-generalization-
specific; comparing (b) vs (c) isolates whether the failure is specific
to real-data imperfection vs. the synthetic-trained potential itself.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experimental_dataset import ExperimentalVLEDataset  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402
from rdkit_featurizer import molecule_to_graph  # noqa: E402
from real_flash_solver import bubble_point_solve_classical, bubble_point_solve_learned  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
from train_stage1 import ModelBundle, MODELS_DIR  # noqa: E402
from flash_proxy import DirectVolumeProxy  # noqa: E402

torch.set_num_threads(1)
OUT_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "results"

TRAINING_FLUIDS = ["propane", "n-butane", "methane", "R134a"]
HELDOUT_FLUIDS = ["cyclopentane", "neopentane", "n-octane", "1-hexene",
                   "R152a", "R1336mzz(Z)", "R1233zd(E)", "R236fa"]
T_R_GRID = [0.6, 0.7, 0.8, 0.9]


def main() -> int:
    dataset = restrict_dataset_to_test(ExperimentalVLEDataset())  # only used for fluid_meta lookup
    model = ModelBundle()
    ckpt = torch.load(str(MODELS_DIR / "ensemble" / "member_0.pt"), map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    proxy = DirectVolumeProxy()
    proxy.load_state_dict(ckpt["proxy"])
    proxy.eval()

    rows = []
    for group_name, fluids in (("training", TRAINING_FLUIDS), ("held-out", HELDOUT_FLUIDS)):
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
                # pr_ln_phi expects per-COMPONENT (batch, 2) Tc/Pc/omega - the
                # dummy second "component" is an exact copy of the same pure
                # fluid, harmless since z_2=0 kills every one of its terms
                Tc_t = torch.tensor([[Tc, Tc]], dtype=torch.float32)
                Pc_t = torch.tensor([[Pc, Pc]], dtype=torch.float32)
                omega_t = torch.tensor([[omega, omega]], dtype=torch.float32)
                k_ij_t = torch.zeros(1, 1)
                P_init_classical = torch.tensor([[Pc * 0.3]])  # generic, well inside typical Psat range

                classical = bubble_point_solve_classical(
                    T_t, x_t, Tc_t, Pc_t, omega_t, k_ij_t,
                    P_init=P_init_classical, y_init=x_t.clone(),
                )
                P_pr_sat = classical["P"].item()
                if not classical["converged"].item() or P_pr_sat <= 0:
                    continue  # skip T_r points where even the classical solver doesn't converge cleanly

                Tc1_t = torch.tensor([[Tc]]); Tc2_t = torch.tensor([[Tc]])
                Vc1_t = torch.tensor([[Vc]]); Vc2_t = torch.tensor([[Vc]])
                is_pure_t = torch.tensor([[True]])
                P_init_t = torch.tensor([[P_pr_sat]])

                learned = bubble_point_solve_learned(
                    model.eos, proxy, T_t, x_t, h_1, h_1, k_12,
                    Tc1_t, Tc2_t, Vc1_t, Vc2_t, is_pure_t, P_init_t, x_t.clone(),
                    n_outer=60, tol=1e-6, n_newton_steps=10,
                )
                P_learned = learned["P"].item()
                rel_err = abs(P_learned - P_pr_sat) / P_pr_sat
                # a bit-exact match to the (already-correct) starting guess is
                # the solver getting stuck at init (trivial-collapse failure,
                # P_best never updated from P.clone()) - NOT genuine
                # convergence; flagged separately so it isn't miscounted as
                # a real "within 5%" success in the summary below
                stuck_at_init = abs(P_learned - P_pr_sat) < 1e-6 * P_pr_sat and not bool(learned["converged"].item())
                converged = bool(learned["converged"].item())

                rows.append({"group": group_name, "fluid": fluid, "T_r": T_r,
                             "P_pr_sat": P_pr_sat, "P_learned": P_learned, "rel_err": rel_err,
                             "converged": converged, "stuck_at_init": stuck_at_init,
                             "v_r_rel_diff": learned["v_r_rel_diff"].item()})
                flag = " [STUCK-AT-INIT, not genuine]" if stuck_at_init else (" [converged]" if converged else "")
                print(f"[{group_name}] {fluid} Tr={T_r}: PR_sat={P_pr_sat:.1f} Pa, "
                      f"learned={P_learned:.1f} Pa, rel.err={100*rel_err:.1f}%{flag}")

    with open(OUT_DIR / "diagnostic_C_results.json", "w") as f:
        json.dump(rows, f, indent=2)

    print(f"\n{'='*60}\nSUMMARY (all points, including stuck-at-init)\n{'='*60}")
    for group_name in ("training", "held-out"):
        errs = [r["rel_err"] for r in rows if r["group"] == group_name]
        if errs:
            errs = np.array(errs)
            print(f"{group_name}: n={len(errs)}, median rel.err={100*np.median(errs):.1f}%, "
                  f"within 5%={100*np.mean(errs < 0.05):.1f}%")

    print(f"\n{'='*60}\nSUMMARY (stuck-at-init points EXCLUDED - genuine attempts only)\n{'='*60}")
    for group_name in ("training", "held-out"):
        group_rows = [r for r in rows if r["group"] == group_name]
        n_stuck = sum(1 for r in group_rows if r["stuck_at_init"])
        genuine = [r["rel_err"] for r in group_rows if not r["stuck_at_init"]]
        if genuine:
            genuine = np.array(genuine)
            print(f"{group_name}: n={len(genuine)} genuine (+{n_stuck} stuck-at-init excluded), "
                  f"median rel.err={100*np.median(genuine):.1f}%, within 5%={100*np.mean(genuine < 0.05):.1f}%, "
                  f"genuinely converged={sum(1 for r in group_rows if r['converged'])}/{len(group_rows)}")
    print(f"\n(for reference, held-out vs REAL experimental data, already on record: "
          f"median 57.4%, within 5% = 1.5%, warm start)")
    print(f"\nwrote {OUT_DIR / 'diagnostic_C_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
