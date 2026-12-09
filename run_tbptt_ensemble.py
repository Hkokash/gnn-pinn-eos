"""
FPE round-1 review response, Step 4: trains a full K=5 ensemble with the
truncated-BPTT flash-consistency loss (real_flash_solver.
bubble_point_solve_learned_tbptt via train_stage2.py's --flash-warmup-outer),
combined with the same branch-separation term used in both prior
remediation attempts, then runs the (now thread-pinned, reproducible)
real held-out evaluation automatically at the end.

Stage-2-only continuation (not from-scratch like train_ensemble.py) -
mirrors exactly how the two already-reported remediation attempts
(branch-separation-only, flash-consistency-only) and the randomstart
exploration were trained: start from the existing stage1_pretrain_best.pt
+ proxy_best.pt, vary only Stage 2's loss weights and seed per member.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
MODELS_DIR = SRC_DIR.parents[1] / "03-computation" / "models"
RESULTS_DIR = SRC_DIR.parents[1] / "03-computation" / "results"
ENSEMBLE_DIR = MODELS_DIR / "ensemble_tbptt"
K_MEMBERS = 5
SEED_BASE = 601  # distinct block from prior attempts (101-105 prod, 201/301/etc exploration)

# same branch-separation + flash weights as the already-reported Step 3
# attempt (results.tex: "combined with the branch-separation term above"),
# ADDING flash_warmup_outer=25 (~30 total outer iterations vs eval's 60 -
# the largest affordable without re-triggering the graph-explosion bug
# real_flash_solver.py's docstrings describe) as the one new variable.
COMMON_ARGS = [
    "--w-separation", "1.0",
    "--min-log-sep", "1.0",
    "--w-flash", "1.0",
    "--flash-n-outer", "5",
    "--flash-n-newton", "3",
    "--flash-warmup-outer", "25",
    "--v-r-threshold", "1.5",
    "--w-branch", "1.0",
    "--w-branch-proxy", "1.0",
    "--select-by", "total",
    "--epochs", "100",
]


def main() -> int:
    ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for k in range(K_MEMBERS):
        seed = SEED_BASE + k
        ckpt = ENSEMBLE_DIR / f"member_{k}.pt"
        print(f"\n[run_tbptt_ensemble] ===== member {k} (seed={seed}) =====", file=sys.stderr)
        subprocess.run(
            [sys.executable, str(SRC_DIR / "train_stage2.py"),
             "--seed", str(seed), "--checkpoint", str(ckpt)] + COMMON_ARGS,
            check=True, cwd=str(SRC_DIR),
        )
        print(f"[run_tbptt_ensemble] member {k} done at t={time.time()-t0:.1f}s -> {ckpt}", file=sys.stderr)

    print(f"\n[run_tbptt_ensemble] ALL {K_MEMBERS} MEMBERS DONE in {time.time()-t0:.1f}s. "
          f"Running deterministic held-out evaluation...", file=sys.stderr)
    out_csv = RESULTS_DIR / "real_flash_heldout_tbptt.csv"
    subprocess.run(
        [sys.executable, str(SRC_DIR / "run_real_flash_on_heldout.py"),
         "--ensemble-dir", str(ENSEMBLE_DIR), "--out-csv", str(out_csv)],
        check=True, cwd=str(SRC_DIR),
    )
    print(f"[run_tbptt_ensemble] evaluation complete -> {out_csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
