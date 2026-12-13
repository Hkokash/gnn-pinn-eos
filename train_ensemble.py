"""
Milestone 5: K=5 Deep Ensemble UQ training wrapper.

For each ensemble member k in {0,...,4}:
  1. Seed torch with 101+k (PI-specified per-member seeds 101-105).
  2. Bootstrap an 80/20 split of the 56 TRAINING fluids (never the 8
     held-out fluids - those must never appear in any training data,
     synthetic or experimental, per this project's zero-shot validation
     design). Filters the synthetic dataset down to only points whose
     fluid(s) are in the sampled 80% subset, so each member sees a
     slightly different composition of training chemistry.
  3. Run Stage 1 pretraining on that bootstrap subset (calls
     train_stage1.train_stage1() directly - reusing the exact same
     validated function the single production run uses, not a
     reimplementation).
  4. Train a per-member Direct Flash Proxy against that member's own
     trained GNN (invoked as a subprocess against train_flash_proxy.py -
     reuses the exact validated CLI entry point rather than duplicating
     its training loop).
  5. Run Stage 2 fine-tuning (GNN frozen, GSML+PINN_pure+PINN_mix+proxy
     trainable) on the FULL 900-point experimental set - NOT bootstrapped,
     since the PI's bootstrap instruction specifically scoped "a
     randomized 80/20 split of the 56 training fluids" (i.e. Stage 1's
     synthetic-pretraining roster), not the Stage 2 experimental compound
     set. Ensemble diversity comes from (a) different random init per
     member and (b) different Stage-1 training-fluid composition; Stage 2
     fine-tunes each member's already-diverse potential toward the same
     real-world target, which is standard deep-ensemble practice (bootstrap
     the large pretraining corpus, not the tiny fine-tuning set).
  6. Save the bundled {model, proxy} state to ensemble/member_{k}.pt.

NOT YET EXECUTED as of this script's creation (2026-07-09) - per PI's
explicit chosen sequencing (see decisions.log), the K=5 ensemble is
deferred until the single best-model pipeline (stage1_pretrain_best.pt
-> proxy_best.pt -> stage2_finetune_best.pt) is verified to actually
converge well. Run this only after that verification.

Estimated cost: ~5x the single-pipeline cost (~5.5+ hours), since each
member repeats Stage 1 pretraining on ~80% of the 1.5M-point dataset.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SyntheticPRDataset  # noqa: E402
from train_stage1 import train_stage1  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "data"
MODELS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "models"
ENSEMBLE_DIR = MODELS_DIR / "ensemble"
SRC_DIR = Path(__file__).resolve().parent

K_MEMBERS = 5
BOOTSTRAP_FRACTION = 0.8


def bootstrap_fluid_subset(dataset: SyntheticPRDataset, seed: int) -> torch.utils.data.Subset:
    """Filters `dataset` down to points where every fluid involved
    (fluid_1, and fluid_2 for binary points) is in an 80%-sampled subset
    of the 56 TRAINING fluids - held-out fluids are never in this
    dataset's roster to begin with (see generate_synthetic_data.py), so
    this only ever touches the training-fluid composition, never the
    zero-shot test set."""
    with open(DATA_DIR / "training_inchikeys.json") as f:
        all_training_fluids = sorted(json.load(f).keys())

    rng = np.random.default_rng(seed)
    n_keep = max(1, int(round(BOOTSTRAP_FRACTION * len(all_training_fluids))))
    kept = set(rng.choice(all_training_fluids, size=n_keep, replace=False).tolist())

    f1_in = np.isin(dataset.fluid_1, list(kept))
    f2_in = dataset.is_pure | np.isin(dataset.fluid_2, list(kept))
    mask = f1_in & f2_in
    idx = np.where(mask)[0]
    print(f"[train_ensemble] bootstrap seed={seed}: kept {len(kept)}/{len(all_training_fluids)} fluids "
          f"-> {len(idx):,}/{len(dataset)} points", file=sys.stderr)
    return torch.utils.data.Subset(dataset, idx.tolist())


def run_member(k: int, seed: int, device: str, ensemble_dir: Path = ENSEMBLE_DIR,
                stage1_epochs: int = 50, stage1_batch_size: int = 4096,
                proxy_epochs: int = 20, stage2_epochs: int = 100,
                w_branch_vapor: float = 0.0, w_branch_vapor_proxy: float = 0.0,
                w_order: float = 0.0, delta_v: float = 1.5) -> Path:
    t_member_start = time.time()
    print(f"\n[train_ensemble] ===== member {k} (seed={seed}) =====", file=sys.stderr)
    done_ckpt = ensemble_dir / f"member_{k}.pt"
    # Resume support: completed members are not retrained. Stage 2 writes member_{k}.pt
    # during training, and the _stage1 file is deleted only after Stage 2 completes, so
    # a leftover _stage1 file means the member was interrupted and must be retrained.
    if done_ckpt.exists() and not (ensemble_dir / f"_member_{k}_stage1.pt").exists():
        print(f"[train_ensemble] member {k} already done -> skipping ({done_ckpt})", file=sys.stderr)
        return done_ckpt

    full_dataset = SyntheticPRDataset()
    member_subset = bootstrap_fluid_subset(full_dataset, seed=seed)

    member_stage1_ckpt = ensemble_dir / f"_member_{k}_stage1.pt"
    member_proxy_ckpt = ensemble_dir / f"_member_{k}_proxy.pt"
    member_stage2_ckpt = ensemble_dir / f"member_{k}.pt"

    print(f"[train_ensemble] member {k}: Stage 1 pretraining...", file=sys.stderr)
    # w_stab=100 (2026-07-18, see decisions.log): after fixing l_stability's
    # dimensional-consistency bug, w_stab=1.0 measurably weakened mechanical-
    # stability enforcement relative to the old (dimensionally-buggy but
    # accidentally very strong) penalty - a real 0% -> 0.88% violation rate
    # increase on the real synthetic validation set. A quick sweep (150k
    # points, 8 epochs) showed violation rate falling from 1.34% (w_stab=1)
    # to 1.11% (w_stab=100) to 0.66% (w_stab=10000), a real but sub-linear
    # improvement - w_stab=100 was chosen as a reasonable middle ground
    # rather than chasing an exact match to the old bug's incidental 0%.
    train_stage1(member_subset, device, n_epochs=stage1_epochs, batch_size=stage1_batch_size,
                 lr=1e-3, weight_decay=1e-4, seed=seed, checkpoint_path=member_stage1_ckpt,
                 log_prefix=f"[train_ensemble][member{k}][stage1]", w_stab=100.0)

    print(f"[train_ensemble] member {k}: Direct Flash Proxy training...", file=sys.stderr)
    subprocess.run([sys.executable, str(SRC_DIR / "train_flash_proxy.py"),
                     "--epochs", str(proxy_epochs),
                     "--gnn-checkpoint", str(member_stage1_ckpt),
                     "--checkpoint", str(member_proxy_ckpt)],
                    check=True, cwd=str(SRC_DIR))

    print(f"[train_ensemble] member {k}: Stage 2 fine-tuning (full 900-point experimental set)...",
          file=sys.stderr)
    # Branch-fix args (2026-07-18, see decisions.log) match the single
    # model's final recipe (v_r_threshold=1.5, w_branch=w_branch_proxy=1.0,
    # select-by=total) rather than train_stage2.py's bare defaults. This
    # ensemble retrain is from-scratch (not a continuation of an
    # already-Stage-2-tuned checkpoint), so it also resolves the
    # from-scratch-vs-continuation asymmetry disclosed as a limitation in
    # conclusion.tex - each member now gets the liquid-branch regularizer
    # from the start of its own Stage 2 training, same as the single model.
    subprocess.run([sys.executable, str(SRC_DIR / "train_stage2.py"),
                     "--epochs", str(stage2_epochs),
                     "--init-checkpoint", str(member_stage1_ckpt),
                     "--proxy-checkpoint", str(member_proxy_ckpt),
                     "--checkpoint", str(member_stage2_ckpt),
                     "--seed", str(seed),
                     "--v-r-threshold", "1.5",
                     "--w-branch", "1.0",
                     "--w-branch-proxy", "1.0",
                     "--w-branch-vapor", str(w_branch_vapor),
                     "--w-branch-vapor-proxy", str(w_branch_vapor_proxy),
                     "--w-order", str(w_order),
                     "--delta-v", str(delta_v),
                     "--select-by", "total"],
                    check=True, cwd=str(SRC_DIR))

    member_stage1_ckpt.unlink(missing_ok=True)
    member_proxy_ckpt.unlink(missing_ok=True)

    print(f"[train_ensemble] member {k} DONE in {time.time()-t_member_start:.1f}s "
          f"-> {member_stage2_ckpt}", file=sys.stderr)
    return member_stage2_ckpt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-base", type=int, default=101,
                         help="First member's seed; members use seed_base, seed_base+1, ..., "
                              "seed_base+K-1. Default 101 reproduces the original production "
                              "ensemble (seeds 101-105).")
    parser.add_argument("--output-dir", type=str, default="ensemble",
                         help="Subdirectory of 03-computation/models/ to write member_{k}.pt into. "
                              "Default 'ensemble' is the production ensemble directory - pass a "
                              "distinct name (e.g. 'ensemble_seed201') for an independent "
                              "reproducibility re-run so the production checkpoints are never "
                              "overwritten.")
    parser.add_argument("--w-branch-vapor", type=float, default=0.0,
                         help="Weight for the vapor-branch regime penalty (see "
                              "train_stage2.vapor_branch_density_loss). 0.0 (default) reproduces "
                              "the original production recipe, which has no vapor-branch regime "
                              "constraint at all.")
    parser.add_argument("--w-branch-vapor-proxy", type=float, default=0.0)
    parser.add_argument("--w-order", type=float, default=0.0,
                         help="Weight for the Volume-Ordering Constraint (see "
                              "train_stage2.volume_ordering_loss). 0.0 (default) disables it.")
    parser.add_argument("--delta-v", type=float, default=1.5)
    args = parser.parse_args()

    member_seeds = [args.seed_base + k for k in range(K_MEMBERS)]
    ensemble_dir = MODELS_DIR / args.output_dir

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train_ensemble] device={device}, K={K_MEMBERS} members, seeds={member_seeds}, "
          f"output_dir={ensemble_dir}, w_branch_vapor={args.w_branch_vapor}, "
          f"w_branch_vapor_proxy={args.w_branch_vapor_proxy}, w_order={args.w_order}, "
          f"delta_v={args.delta_v}", file=sys.stderr)
    ensemble_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for k, seed in enumerate(member_seeds):
        run_member(k, seed, device, ensemble_dir=ensemble_dir,
                   w_branch_vapor=args.w_branch_vapor, w_branch_vapor_proxy=args.w_branch_vapor_proxy,
                   w_order=args.w_order, delta_v=args.delta_v)
    print(f"\n[train_ensemble] ALL {K_MEMBERS} MEMBERS COMPLETE in {time.time()-t0:.1f}s -> {ensemble_dir}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
