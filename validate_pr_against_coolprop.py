"""
Manuscript response to peer_review_report.md point 3.9: the original PR
implementation validation (03-computation/scripts/generate_synthetic_data.py)
checked only methane at a single T=250K against CoolProp's own PR
backend. This script broadens that to 8 fluids (spanning both the
56-fluid training roster and the 8 held-out compounds, hydrocarbons and
halocarbons) across 5 reduced temperatures each (T_r = 0.7-1.3, sampled
at the compressed-liquid or vapor root depending on regime), comparing
this project's own PR Z-factor and fugacity coefficient
(pr_baseline.pr_ln_phi / solve_cubic_volume_roots_classical, the same
formulas used throughout this work, not a reimplementation) against
CoolProp's independent PR backend (CoolProp.AbstractState('PR', ...)).

Run directly: writes 03-computation/results/pr_validation_coolprop.csv
and prints a summary used to populate the manuscript's expanded
validation table.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import chemicals
import CoolProp.CoolProp as CP
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pr_baseline import R_GAS, pr_ln_phi, solve_cubic_volume_roots_classical  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "data"
RESULTS_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "pr_validation_coolprop.csv"

# 8 fluids: 4 from the 56-fluid training roster (looked up by CAS via
# chemicals.CAS_from_any), 4 from the 8 held-out compounds (looked up via
# this project's own held_out_inchikeys.json, the same registry
# experimental_dataset.py uses, since informal names like "R152a" are not
# always resolvable by chemicals' own name search) - (project label,
# CoolProp fluid name, CAS override or None)
with open(DATA_DIR / "held_out_inchikeys.json") as _f:
    _HELD_OUT_META = json.load(_f)

FLUIDS = [
    ("methane", "Methane", None), ("propane", "Propane", None), ("n-butane", "n-Butane", None),
    ("R134a", "R134a", None),
    ("cyclopentane", "Cyclopentane", _HELD_OUT_META.get("cyclopentane", {}).get("cas")),
    ("neopentane", "Neopentane", _HELD_OUT_META.get("neopentane", {}).get("cas")),
    ("n-octane", "n-Octane", _HELD_OUT_META.get("n-octane", {}).get("cas")),
    ("R152a", "R152a", _HELD_OUT_META.get("R152a", {}).get("cas")),
]
T_R_GRID = [0.7, 0.85, 1.0, 1.15, 1.3]


def main() -> int:
    rows = []
    for label, cp_name, cas_override in FLUIDS:
        cas = cas_override if cas_override is not None else chemicals.CAS_from_any(label)
        Tc = chemicals.Tc(cas)
        Pc = chemicals.Pc(cas)
        omega = chemicals.omega(cas)

        for T_r in T_R_GRID:
            T = T_r * Tc
            # pressure from CoolProp at a representative density each side of
            # the dome is awkward without a flash; instead fix P via the
            # PR-consistent choice of using CoolProp's OWN PR-backend
            # saturation/compressed-state at this T and a representative
            # reduced pressure, so both implementations are asked the exact
            # same (T, P) query - avoids any asymmetry from picking a root.
            P_r = 0.5 if T_r < 1.0 else 1.5  # subcritical: below Pc; supercritical: above
            P = P_r * Pc

            AS = CP.AbstractState("PR", cp_name)
            try:
                AS.update(CP.PT_INPUTS, P, T)
                Z_cp = AS.keyed_output(CP.iZ)
                phi_cp = AS.fugacity_coefficient(0)
            except Exception as e:  # noqa: BLE001
                rows.append({"fluid": label, "T_r": T_r, "P_r": P_r, "status": f"coolprop_error:{e}"})
                continue

            T_t = torch.tensor([[T]], dtype=torch.float64)
            P_t = torch.tensor([[P]], dtype=torch.float64)
            Tc_t = torch.tensor([[Tc, Tc]], dtype=torch.float64)
            Pc_t = torch.tensor([[Pc, Pc]], dtype=torch.float64)
            omega_t = torch.tensor([[omega, omega]], dtype=torch.float64)
            z_t = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
            k_ij = torch.zeros((1, 1), dtype=torch.float64)

            out = solve_cubic_volume_roots_classical(T_t, P_t, z_t, Tc_t, Pc_t, omega_t, k_ij)
            # Vapor root for supercritical/vapor-like queries, liquid root for
            # compressed-liquid queries - matches which branch CoolProp's
            # single-phase PT flash actually lands on for that regime.
            Z_ours = out["Z_L"] if T_r < 1.0 and P_r < 1.0 else out["Z_V"]
            ln_phi_ours = pr_ln_phi(T_t, P_t, z_t, Tc_t, Pc_t, omega_t, k_ij, Z_ours)
            phi_ours = float(torch.exp(ln_phi_ours[0, 0]))
            Z_ours_val = float(Z_ours[0, 0])

            rows.append({
                "fluid": label, "T_r": T_r, "P_r": P_r,
                "Z_ours": Z_ours_val, "Z_coolprop": Z_cp,
                "Z_abs_diff": abs(Z_ours_val - Z_cp),
                "phi_ours": phi_ours, "phi_coolprop": phi_cp,
                "phi_rel_diff_pct": 100.0 * abs(phi_ours - phi_cp) / abs(phi_cp),
                "status": "ok",
            })

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["fluid", "T_r", "P_r", "Z_ours", "Z_coolprop", "Z_abs_diff",
                  "phi_ours", "phi_coolprop", "phi_rel_diff_pct", "status"]
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    ok_rows = [r for r in rows if r["status"] == "ok"]
    z_diffs = np.array([r["Z_abs_diff"] for r in ok_rows])
    phi_diffs = np.array([r["phi_rel_diff_pct"] for r in ok_rows])
    print(f"[pr_validation] {len(ok_rows)}/{len(rows)} points OK "
          f"across {len(FLUIDS)} fluids x {len(T_R_GRID)} reduced temperatures", file=sys.stderr)
    print(f"[pr_validation] Z abs diff: max={z_diffs.max():.2e} mean={z_diffs.mean():.2e}", file=sys.stderr)
    print(f"[pr_validation] fugacity coeff rel diff [%]: max={phi_diffs.max():.4f} mean={phi_diffs.mean():.4f}",
          file=sys.stderr)
    print(f"[pr_validation] wrote {RESULTS_CSV}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
