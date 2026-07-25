"""
Phase 1 of the Q1-reproducibility push (user-requested, 2026-07-19): the
manuscript's headline ensemble numbers (isofugacity residual, near-critical
robustness, absolute-pressure accuracy, liquid/vapor branch bifurcation)
all come from a SINGLE from-scratch K=5 ensemble training run (seeds
101-105). A separate seed-variance investigation already found the
near-critical metric highly sensitive to seed (Section 3, computation.tex),
which means every other single-run number in the paper is equally suspect
by the same logic. This script trains 3 additional, fully independent K=5
ensembles (seed bases 201, 301, 401 - never touching the production
ensemble at seed base 101) and re-runs the exact same validated evaluation
scripts against all 4 ensembles (the original plus the 3 new ones), so the
paper can report mean +/- std across independent trainings instead of a
single run.

Each seed block is trained into its own models/ensemble_seed{base}/
directory (train_ensemble.py --seed-base/--output-dir, added for this
purpose) and evaluated with --skip-figures / distinct --out paths so the
production ensemble and the manuscript's actual figures/tables are never
touched by this script.

Designed to run unattended for ~18-30 hours (3 x ~6-8h ensemble trainings
plus cheap evaluation passes): each major step is wrapped so a failure in
one seed block is logged and does not abort the remaining blocks, and
progress is written incrementally (not only at the very end) so partial
results are inspectable if the process is interrupted.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "models"
RESULTS_ROOT = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "multiseed"
PYTHON = sys.executable

# seed_base=101 is the already-trained PRODUCTION ensemble (models/ensemble/) -
# re-evaluated here (not retrained) so all 4 blocks are scored by the exact
# same scripts for a fair comparison. 201/301/401 are fresh, independent
# from-scratch ensembles.
SEED_BLOCKS = [101, 201, 301, 401]


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, file=sys.stderr, flush=True)
    with open(RESULTS_ROOT / "driver.log", "a") as f:
        f.write(line + "\n")


def run(cmd: list[str], label: str) -> bool:
    log(f"START {label}: {' '.join(cmd)}")
    t0 = time.time()
    try:
        subprocess.run(cmd, check=True, cwd=str(SRC_DIR))
    except subprocess.CalledProcessError as e:
        log(f"FAILED {label} after {time.time()-t0:.0f}s: {e}")
        return False
    log(f"DONE {label} in {time.time()-t0:.0f}s")
    return True


def pressure_accuracy_summary(diagnostic_csv: Path) -> dict:
    """Reproduces analyze_pressure_stratification.py's overall (non-tiered)
    accuracy numbers directly from a diagnostic_per_point.csv - catastrophic
    tail (>1000% error) and within-5% fraction, on the ensemble-mean
    prediction, deduplicated to one row per experimental point (liquid
    branch only, since abs_rel_pressure_error is branch-invariant per point,
    exactly as analyze_pressure_stratification.py does)."""
    rows = [r for r in csv.DictReader(open(diagnostic_csv)) if r["branch"] == "liquid"]
    err = np.array([float(r["abs_rel_pressure_error"]) for r in rows])
    return {
        "n_points": len(err),
        "median_pct_error": float(np.median(err) * 100),
        "mean_pct_error": float(np.mean(err) * 100),
        "frac_within_5pct": float(np.mean(err < 0.05) * 100),
        "frac_above_1000pct": float(np.mean(err > 10) * 100),
    }


def evaluate_ensemble(seed_base: int, ensemble_dir: Path, results_dir: Path) -> dict:
    results_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"seed_base": seed_base, "ensemble_dir": str(ensemble_dir)}

    if run([PYTHON, "benchmark_pareto.py", "--ensemble-dir", str(ensemble_dir),
            "--out", str(results_dir / "benchmark_pareto.csv")], f"seed{seed_base}:pareto"):
        rows = list(csv.DictReader(open(results_dir / "benchmark_pareto.csv")))
        ens_row = next((r for r in rows if r["method"] == "gnn_pinn_ensemble_k5"), None)
        if ens_row is not None:
            summary["isofugacity_residual_mean"] = float(ens_row["isofugacity_residual_mean"])
            summary["isofugacity_residual_median"] = float(ens_row["isofugacity_residual_median"])

    if run([PYTHON, "benchmark_convergence.py", "--ensemble-dir", str(ensemble_dir),
            "--out", str(results_dir / "benchmark_convergence.csv")], f"seed{seed_base}:convergence"):
        rows = list(csv.DictReader(open(results_dir / "benchmark_convergence.csv")))
        rates = [float(r["ensemble_mean_rate_unphysical"]) for r in rows if "ensemble_mean_rate_unphysical" in r]
        if rates:
            summary["near_critical_unphysical_pct"] = float(np.mean(rates) * 100)

    diagnostic_csv = results_dir / "diagnostic_per_point.csv"
    if run([PYTHON, "make_diagnostic_figures.py", "--ensemble-dir", str(ensemble_dir),
            "--out-csv", str(diagnostic_csv), "--skip-figures"], f"seed{seed_base}:diagnostic"):
        summary["pressure_accuracy"] = pressure_accuracy_summary(diagnostic_csv)

    if run([PYTHON, "compute_branch_bifurcation.py", "--ensemble-dir", str(ensemble_dir),
            "--out", str(results_dir / "branch_bifurcation.json")], f"seed{seed_base}:bifurcation"):
        summary["branch_bifurcation"] = json.load(open(results_dir / "branch_bifurcation.json"))

    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def aggregate(all_summaries: list[dict]) -> dict:
    def collect(path_fn):
        vals = []
        for s in all_summaries:
            try:
                vals.append(path_fn(s))
            except (KeyError, TypeError):
                pass
        return vals

    def stats(vals):
        if not vals:
            return None
        arr = np.array(vals, dtype=float)
        return {"n": len(arr), "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, "values": vals}

    return {
        "isofugacity_residual_mean": stats(collect(lambda s: s["isofugacity_residual_mean"])),
        "isofugacity_residual_median": stats(collect(lambda s: s["isofugacity_residual_median"])),
        "near_critical_unphysical_pct": stats(collect(lambda s: s["near_critical_unphysical_pct"])),
        "pressure_within_5pct": stats(collect(lambda s: s["pressure_accuracy"]["frac_within_5pct"])),
        "pressure_catastrophic_tail_pct": stats(collect(lambda s: s["pressure_accuracy"]["frac_above_1000pct"])),
        "liquid_branch_bifurcation_pct": stats(collect(lambda s: s["branch_bifurcation"]["liquid"]["pct_bifurcating"])),
        "vapor_branch_bifurcation_pct": stats(collect(lambda s: s["branch_bifurcation"]["vapor"]["pct_bifurcating"])),
    }


def main() -> int:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    log(f"===== multiseed reproducibility run starting: seed blocks {SEED_BLOCKS} =====")

    all_summaries = []
    for seed_base in SEED_BLOCKS:
        results_dir = RESULTS_ROOT / f"seed_{seed_base}"
        if seed_base == 101:
            ensemble_dir = MODELS_DIR / "ensemble"
            log(f"seed_base=101 is the production ensemble at {ensemble_dir} - evaluating only, not retraining")
        else:
            ensemble_dir = MODELS_DIR / f"ensemble_seed{seed_base}"
            already_trained = (ensemble_dir / "member_4.pt").exists()
            if already_trained:
                log(f"seed_base={seed_base}: ensemble already trained at {ensemble_dir} - skipping training")
            else:
                ok = run([PYTHON, "train_ensemble.py", "--seed-base", str(seed_base),
                          "--output-dir", f"ensemble_seed{seed_base}"], f"seed{seed_base}:train")
                if not ok:
                    log(f"seed_base={seed_base}: training FAILED - skipping evaluation for this block")
                    continue

        summary = evaluate_ensemble(seed_base, ensemble_dir, results_dir)
        all_summaries.append(summary)

        agg = aggregate(all_summaries)
        with open(RESULTS_ROOT / "aggregate_summary.json", "w") as f:
            json.dump({"completed_seed_blocks": [s["seed_base"] for s in all_summaries],
                       "aggregate": agg}, f, indent=2)
        log(f"seed_base={seed_base} COMPLETE - aggregate_summary.json updated "
            f"({len(all_summaries)}/{len(SEED_BLOCKS)} blocks done)")

    log(f"===== multiseed reproducibility run FINISHED: {len(all_summaries)}/{len(SEED_BLOCKS)} blocks completed =====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
