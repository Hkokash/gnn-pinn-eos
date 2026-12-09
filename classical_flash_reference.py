"""Genuine classical bubble-point flash on the 201 held-out test points, with the
same protocol as the learned model (run_real_flash_on_heldout.py): T and x given,
P and y solved for, P_exp used only for scoring; warm start (P_init = P_exp) and
cold start (P_init = 1 atm).

Two Peng-Robinson references:
  - k_ij = 0 for every binary (plain PR);
  - k_ij fitted per binary pair on that pair's TRAIN/VAL points only (grid search
    minimizing median relative bubble-pressure error), then applied to the pair's
    test points. Pairs with no train/val points fall back to k_ij = 0 and are counted.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

from experimental_dataset import ExperimentalVLEDataset  # noqa: E402
from held_out_split import load_or_build_split  # noqa: E402
from real_flash_solver import bubble_point_solve_classical  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "03-computation" / "results"
ATM = 101325.0
KIJ_GRID = np.round(np.arange(-0.30, 0.3001, 0.005), 4)


def arrays(ds, idx):
    idx = np.asarray(idx)
    f2 = np.where(ds.is_pure[idx], ds.fluid_1[idx], ds.fluid_2[idx])
    t = lambda a: torch.tensor(np.asarray(a, dtype=np.float64)).unsqueeze(1)
    x1 = np.where(ds.is_pure[idx], 1.0, ds.x1[idx])
    return {
        "T": t(ds.T[idx]), "P": t(ds.P[idx]),
        "x": torch.cat([t(x1), t(1.0 - x1)], 1),
        "Tc": torch.cat([t(ds.Tc1[idx]), t([ds.fluid_meta[f]["Tc"] for f in f2])], 1),
        "Pc": torch.cat([t(ds.Pc1[idx]), t([ds.fluid_meta[f]["Pc"] for f in f2])], 1),
        "om": torch.cat([t(ds.omega1[idx]), t([ds.fluid_meta[f]["omega"] for f in f2])], 1),
        "pair": [(a, b) for a, b in zip(ds.fluid_1[idx], f2)],
        "pure": ds.is_pure[idx], "fluid": ds.fluid_1[idx],
    }


def solve(a, kij, warm):
    n = a["T"].shape[0]
    P0 = a["P"].clone() if warm else torch.full((n, 1), ATM, dtype=torch.float64)
    r = bubble_point_solve_classical(a["T"], a["x"], a["Tc"], a["Pc"], a["om"],
                                     torch.as_tensor(kij, dtype=torch.float64).reshape(n, 1),
                                     P0, a["x"].clone())
    P = r["P"][:, 0].numpy()
    ok = r["converged"][:, 0].numpy() & np.isfinite(P) & (P > 0)
    return P, ok


def rel_err(P, Pexp):
    return np.abs(P - Pexp) / Pexp


def main():
    ds = ExperimentalVLEDataset()
    split = load_or_build_split()
    tr, te = arrays(ds, split["train_val_idx"]), arrays(ds, split["test_idx"])

    # fit k_ij per binary pair on train/val points only
    fitted = {}
    tr_pairs = defaultdict(list)
    for i, (pair, pure) in enumerate(zip(tr["pair"], tr["pure"])):
        if not pure:
            tr_pairs[pair].append(i)
    for pair, ii in tr_pairs.items():
        sub = {k: (v[ii] if torch.is_tensor(v) else [v[j] for j in ii] if isinstance(v, list) else v[ii])
               for k, v in tr.items()}
        best = (np.inf, 0.0)
        for k in KIJ_GRID:
            P, ok = solve(sub, np.full(len(ii), k), warm=True)
            e = np.where(ok, rel_err(P, sub["P"][:, 0].numpy()), np.inf)
            med = np.median(e)
            if med < best[0]:
                best = (med, float(k))
        fitted[pair] = best[1]

    rows, summary = [], {}
    n_bin_test = sum(1 for p in te["pure"] if not p)
    n_fallback = sum(1 for pair, p in zip(te["pair"], te["pure"]) if not p and pair not in fitted)
    for label, kij in (("PR_kij0", np.zeros(len(te["pure"]))),
                       ("PR_kijfit", np.array([0.0 if p else fitted.get(pair, 0.0)
                                               for pair, p in zip(te["pair"], te["pure"])]))):
        for cond in ("warm", "cold"):
            P, ok = solve(te, kij, warm=(cond == "warm"))
            e = rel_err(P, te["P"][:, 0].numpy())
            e_all = np.where(ok, e, np.nan)
            summary[(label, cond)] = (np.nanmedian(e_all) * 100, np.nanmean(e_all < 0.05) * 100,
                                      int(ok.sum()), len(ok))
            for i in range(len(P)):
                rows.append({"model": label, "condition": cond, "fluid": te["fluid"][i],
                             "is_pure": bool(te["pure"][i]), "kij": kij[i],
                             "P_exp": float(te["P"][i, 0]), "P_pred": float(P[i]),
                             "converged": bool(ok[i]), "rel_err": float(e[i])})

    with open(OUT / "classical_flash_reference.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("fitted k_ij per pair (train/val only):")
    for pair, k in sorted(fitted.items()):
        print(f"  {pair[0]} + {pair[1]}: {k:+.3f}")
    print(f"test binaries: {n_bin_test}; test binaries with no train/val data for their pair (k_ij=0 fallback): {n_fallback}")
    for (label, cond), (med, w5, nok, n) in summary.items():
        print(f"{label:10s} {cond:4s}: median {med:6.2f}%  within5 {w5:5.1f}%  converged {nok}/{n}")


if __name__ == "__main__":
    main()
