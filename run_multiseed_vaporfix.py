"""
Phase 2 verification (user-requested, 2026-07-22): the vapor-branch regime
penalty (train_stage2.vapor_branch_density_loss, w_branch_vapor=1.0) showed
a large improvement on a single seed block (501-505) - vapor bifurcation
99.7%(4-seed baseline mean)->75.6%, misclassification share of that
bifurcation 88.2%->66.2%, within-5% pressure accuracy 47.2%->80.9%, at the
cost of a larger catastrophic tail (0.14%->4.56%, traced to the same
already-disclosed low-pressure n-octane pathology, not a new failure mode).
Since Phase 1 already proved single-run numbers in this project are not
trustworthy on their own (liquid bifurcation alone swung 79-99% across 4
seeds), this result needs the same treatment before it can be reported as a
real fix rather than a lucky seed.

Trains 3 more independent K=5 ensembles with the identical vapor-fix recipe
(seed bases 601, 701, 801; 501 already trained, evaluated only) and
aggregates mean+/-std across all 4, exactly mirroring
run_multiseed_reproducibility.py's Phase 1 methodology (reusing its
evaluate_ensemble/aggregate/pressure_accuracy_summary directly rather than
duplicating them, so both phases are scored identically).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_multiseed_reproducibility import aggregate, evaluate_ensemble  # noqa: E402

SRC_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "models"
RESULTS_ROOT = Path(__file__).resolve().parents[2] / "03-computation" / "results" / "multiseed_vaporfix"
PYTHON = sys.executable

# seed_base=501 already trained (models/ensemble_vaporfix/) with
# w_branch_vapor=w_branch_vapor_proxy=1.0 - evaluated only, not retrained.
# 601/701/801 are fresh, independent from-scratch ensembles with the
# identical recipe, to check whether the single-run improvement holds up.
SEED_BLOCKS = [501, 601, 701, 801]
W_BRANCH_VAPOR = 1.0
W_BRANCH_VAPOR_PROXY = 1.0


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


def main() -> int:
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    log(f"===== vapor-fix multiseed verification starting: seed blocks {SEED_BLOCKS} =====")

    all_summaries = []
    for seed_base in SEED_BLOCKS:
        results_dir = RESULTS_ROOT / f"seed_{seed_base}"
        if seed_base == 501:
            ensemble_dir = MODELS_DIR / "ensemble_vaporfix"
            log(f"seed_base=501 already trained at {ensemble_dir} - evaluating only, not retraining")
        else:
            ensemble_dir = MODELS_DIR / f"ensemble_vaporfix_seed{seed_base}"
            already_trained = (ensemble_dir / "member_4.pt").exists()
            if already_trained:
                log(f"seed_base={seed_base}: already trained at {ensemble_dir} - skipping training")
            else:
                ok = run([PYTHON, "train_ensemble.py", "--seed-base", str(seed_base),
                          "--output-dir", f"ensemble_vaporfix_seed{seed_base}",
                          "--w-branch-vapor", str(W_BRANCH_VAPOR),
                          "--w-branch-vapor-proxy", str(W_BRANCH_VAPOR_PROXY)],
                         f"seed{seed_base}:train")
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

    log(f"===== vapor-fix multiseed verification FINISHED: "
        f"{len(all_summaries)}/{len(SEED_BLOCKS)} blocks completed =====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
