"""
Milestone 6 (manuscript rework): pressure-range stratification of the
absolute-pressure accuracy already reported in Section 4.4/4.5 (parity
plot, Figure 6). Motivated by a direct visual read of Figure 6: several
held-out fluids (n-octane, cyclopentane in particular) look far worse
than others, and the user asked whether this is fluid-specific or driven
by where each fluid's real data happens to sit in pressure. Reads
directly from 03-computation/results/diagnostic_per_point.csv (the same
source Figure 6 and the calibration figure use) - no numbers are
re-derived or estimated. Deduplicates to one row per experimental point
(branch == "liquid") since P_exp/P_ensemble_mean/abs_rel_pressure_error
are branch-invariant per point in that file.

Tercile cuts are computed from the real log10(P_exp) distribution
(33rd/67th percentile), not chosen to flatter the result.

Writes two CSVs (aggregate tercile stats, and a per-fluid x tercile
cross-tab) consumed by make_pressure_tier_figure.py and the two new
manuscript tables.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

RESULTS_CSV = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "diagnostic_per_point.csv"
OUT_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "results"


def main() -> int:
    rows = [r for r in csv.DictReader(open(RESULTS_CSV)) if r["branch"] == "liquid"]
    P = np.array([float(r["P_exp"]) for r in rows])
    err = np.array([float(r["abs_rel_pressure_error"]) for r in rows])
    fluid = np.array([r["fluid"] for r in rows])

    logP = np.log10(P)
    t1, t2 = np.percentile(logP, [33.33, 66.67])
    tier = np.where(logP < t1, "low", np.where(logP < t2, "mid", "high"))
    tier_bounds = {"low": (P.min(), 10**t1), "mid": (10**t1, 10**t2), "high": (10**t2, P.max())}

    with open(OUT_DIR / "pressure_stratification.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tier", "P_min_Pa", "P_max_Pa", "n", "median_pct_error", "mean_pct_error",
                    "frac_within_5pct", "frac_above_1000pct"])
        for tname in ["low", "mid", "high"]:
            m = tier == tname
            e = err[m]
            w.writerow([tname, f"{tier_bounds[tname][0]:.6g}", f"{tier_bounds[tname][1]:.6g}", int(m.sum()),
                        f"{np.median(e)*100:.4f}", f"{np.mean(e)*100:.4f}",
                        f"{np.mean(e < 0.05)*100:.4f}", f"{np.mean(e > 10)*100:.4f}"])
    print(f"wrote {OUT_DIR / 'pressure_stratification.csv'}", file=sys.stderr)

    with open(OUT_DIR / "per_fluid_pressure_tier.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fluid", "tier", "n", "median_pct_error", "frac_within_5pct", "frac_above_1000pct"])
        for fl in sorted(set(fluid)):
            for tname in ["low", "mid", "high"]:
                m = (fluid == fl) & (tier == tname)
                if m.sum() == 0:
                    w.writerow([fl, tname, 0, "", "", ""])
                    continue
                e = err[m]
                w.writerow([fl, tname, int(m.sum()), f"{np.median(e)*100:.4f}",
                            f"{np.mean(e < 0.05)*100:.4f}", f"{np.mean(e > 10)*100:.4f}"])
    print(f"wrote {OUT_DIR / 'per_fluid_pressure_tier.csv'}", file=sys.stderr)

    print(f"[stratification] tercile cuts: P={10**t1:.6g} Pa, P={10**t2:.6g} Pa", file=sys.stderr)
    for tname in ["low", "mid", "high"]:
        m = tier == tname
        e = err[m]
        print(f"[stratification] {tname}: n={m.sum()}, median={np.median(e)*100:.2f}%, "
              f"frac<5%={np.mean(e < 0.05)*100:.1f}%, frac>1000%={np.mean(e > 10)*100:.1f}%", file=sys.stderr)

    # All-pressure per-fluid accuracy (complements Table 1's isofugacity-only
    # breakdown with the absolute-pressure metric the user's visual read of
    # Figure 6 was actually reacting to).
    with open(OUT_DIR / "per_fluid_pressure_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fluid", "n", "P_min_Pa", "P_max_Pa", "median_pct_error", "mean_pct_error",
                    "frac_within_5pct", "frac_above_1000pct"])
        for fl in sorted(set(fluid)):
            m = fluid == fl
            e = err[m]
            w.writerow([fl, int(m.sum()), f"{P[m].min():.6g}", f"{P[m].max():.6g}",
                        f"{np.median(e)*100:.4f}", f"{np.mean(e)*100:.4f}",
                        f"{np.mean(e < 0.05)*100:.4f}", f"{np.mean(e > 10)*100:.4f}"])
    print(f"wrote {OUT_DIR / 'per_fluid_pressure_accuracy.csv'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
