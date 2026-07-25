"""
Milestone 3/5: Stage 1 (synthetic pretraining) training loop.

Corrected (2026-07-08, see decisions.log) from the PI's original sketch:
model.forward_properties returns a DICT with keys {a_res, Z, P, ln_phi,
dP_dv_r} (not a 3-tuple), and takes v_c_mix as its last argument (not
P_c_mix, which this pipeline never computes/stores - only T_c_mix and
v_c_mix are needed to convert reduced Z back to absolute P, see
unified_model.py). The original sketch's `a_res, Z, ln_phi =
model.forward_properties(..., batch['P_c_mix']...)` would have silently
computed physically wrong pressures (P_c_mix and v_c_mix differ by many
orders of magnitude) rather than raising an error.

EXTENDED (2026-07-09, Milestone 5, see decisions.log) with a real
validation loop and best-checkpoint saving - the original smoke-test-era
version only tracked training loss, never evaluated on the held-out
val_set it created. train_stage1(...) is now a reusable function (not
just a CLI script) so train_ensemble.py can call it directly with a
different seed/fluid-subset/output path per ensemble member without
duplicating the training loop.

NOTE: evaluate_stage1 is deliberately NOT wrapped in torch.no_grad() -
see benchmark_throughput.py's docstring for why: forward_properties
computes P/dP_dv_r/ln_phi via torch.autograd.grad internally (a
double-backward trick), which requires grad tracking even when nothing
here calls .backward() on the result.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SyntheticPRDataset, collate_fn  # noqa: E402
from gnn_encoder import GNNEncoder  # noqa: E402
from losses import stage1_loss  # noqa: E402
from mixing_layer import GraphStructuredMixingLayer  # noqa: E402
from pinn_model import PINNMix, PINNPure  # noqa: E402
from unified_model import UnifiedNeuralEoS  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "models"


class ModelBundle(torch.nn.Module):
    """Wraps gnn/gsml/pinn_pure/pinn_mix + the UnifiedNeuralEoS physics
    layer as a single nn.Module so all parameters are visible to one
    optimizer."""

    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.gnn = GNNEncoder(latent_dim=latent_dim)
        self.gsml = GraphStructuredMixingLayer(latent_dim=latent_dim)
        self.pinn_pure = PINNPure(latent_dim=latent_dim)
        self.pinn_mix = PINNMix()
        self.eos = UnifiedNeuralEoS(self.gnn, self.gsml, self.pinn_pure, self.pinn_mix)

    def forward_properties(self, T_r, v_r, z, batch_g1, batch_g2, T_c_mix, v_c_mix):
        h_1 = self.gnn(batch_g1.x, batch_g1.edge_index, batch_g1.edge_attr, batch_g1.batch)
        h_2 = self.gnn(batch_g2.x, batch_g2.edge_index, batch_g2.edge_attr, batch_g2.batch)
        k_12 = self.gsml(h_1, h_2)
        return self.eos.forward_properties(T_r, v_r, z, h_1, h_2, k_12, T_c_mix, v_c_mix), h_1, h_2, k_12


def train_stage1_epoch(model: ModelBundle, dataloader: DataLoader, optimizer, device: str,
                        w_stab: float = 1.0) -> dict:
    """Returns the per-epoch MEDIAN of each batch's loss breakdown, not
    the mean (2026-07-18, see losses.py's module docstring and
    decisions.log). This affects ONLY what gets printed/plotted for
    Figure 3 - loss.backward() below still uses the real, full,
    unmodified per-batch loss, so the optimizer sees exactly the same
    gradient it always did. A rare batch where the ideal-gas probe
    extrapolates to an enormous value (Huber-bounded in gradient but not
    in value) no longer dominates the epoch's reported number the way a
    mean would, without disabling that term's gradient the way clamping
    the loss itself was found to do."""
    model.train()
    per_batch = {"data": [], "stability": [], "ideal": [], "total": []}

    for batch in dataloader:
        optimizer.zero_grad()

        T_r = batch["T_r"].to(device)
        v_r = batch["v_r"].to(device)
        z = batch["z"].to(device)
        T_c_mix = batch["T_c_mix"].to(device)
        v_c_mix = batch["v_c_mix"].to(device)
        batch_g1 = batch["batch_g1"].to(device)
        batch_g2 = batch["batch_g2"].to(device)

        h_1 = model.gnn(batch_g1.x, batch_g1.edge_index, batch_g1.edge_attr, batch_g1.batch)
        h_2 = model.gnn(batch_g2.x, batch_g2.edge_index, batch_g2.edge_attr, batch_g2.batch)
        k_12 = model.gsml(h_1, h_2)

        loss, breakdown = stage1_loss(
            model.eos, T_r, v_r, z, h_1, h_2, k_12, T_c_mix, v_c_mix,
            batch["a_res_gt"].to(device), batch["Z_gt"].to(device), batch["ln_phi_gt"].to(device),
            batch["is_single_phase"].to(device),
            weights={"w_stab": w_stab},
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        for k in per_batch:
            per_batch[k].append(breakdown[k])

    return {k: float(torch.tensor(v).median()) for k, v in per_batch.items()}


def evaluate_stage1(model: ModelBundle, dataloader: DataLoader, device: str, w_stab: float = 1.0) -> dict:
    model.eval()
    totals = {"data": 0.0, "stability": 0.0, "ideal": 0.0, "total": 0.0}
    n_batches = 0
    for batch in dataloader:
        T_r = batch["T_r"].to(device)
        v_r = batch["v_r"].to(device)
        z = batch["z"].to(device)
        T_c_mix = batch["T_c_mix"].to(device)
        v_c_mix = batch["v_c_mix"].to(device)
        batch_g1 = batch["batch_g1"].to(device)
        batch_g2 = batch["batch_g2"].to(device)

        h_1 = model.gnn(batch_g1.x, batch_g1.edge_index, batch_g1.edge_attr, batch_g1.batch)
        h_2 = model.gnn(batch_g2.x, batch_g2.edge_index, batch_g2.edge_attr, batch_g2.batch)
        k_12 = model.gsml(h_1, h_2)

        _, breakdown = stage1_loss(
            model.eos, T_r, v_r, z, h_1, h_2, k_12, T_c_mix, v_c_mix,
            batch["a_res_gt"].to(device), batch["Z_gt"].to(device), batch["ln_phi_gt"].to(device),
            batch["is_single_phase"].to(device),
            weights={"w_stab": w_stab},
        )
        for k in totals:
            totals[k] += breakdown[k]
        n_batches += 1
    return {k: v / n_batches for k, v in totals.items()}


def train_stage1(dataset, device: str, n_epochs: int, batch_size: int, lr: float,
                  weight_decay: float, seed: int, checkpoint_path: Path | None,
                  log_prefix: str = "[train_stage1]", w_stab: float = 1.0,
                  w_stab_end: float | None = None) -> ModelBundle:
    """Reusable Stage 1 training routine - used by both this module's CLI
    entry point and train_ensemble.py (with a different seed/dataset
    subset/checkpoint path per ensemble member).

    w_stab default changed from the loss functions' own default of 1.0
    (2026-07-18, see decisions.log): after fixing l_stability's dimensional-
    consistency bug (dP_dv_r is now reduced/normalized rather than in
    absolute Pa), the SAME w_stab=1.0 numerically weights a much smaller
    quantity than before, since the old absolute-unit values were often
    huge even for a mild violation - a real, measured effect: on the real
    synthetic validation set, a w_stab=1.0 retrain showed a 0.8847%
    mechanical-stability violation rate where the old (dimensionally
    buggy) checkpoint showed exactly 0%. This is not the loss becoming
    "wrong" - it is the same correct penalty now requiring a larger
    coefficient to enforce as strongly as the old bug accidentally did.

    w_stab_end (2026-07-18): if given, w_stab is linearly annealed from
    `w_stab` at epoch 0 to `w_stab_end` at the final epoch, rather than
    held constant. Motivation: a real comparison of fixed w_stab=1 vs
    w_stab=100 (both full 50-epoch/1.5M-point runs) showed a genuine
    three-way trade-off, not a clean fix - w_stab=100 restored a clean 0%
    unphysical rate but nearly doubled the near-critical accuracy miss
    rate (11-12.5% -> 18-20%) relative to w_stab=1, and both were worse
    than the pre-fix bug's incidental 4.89%. A curriculum where the
    stability penalty is weak while the network is still learning the
    potential surface's overall SHAPE from data, then strong only once
    that shape is largely correct, is a standard technique for exactly
    this kind of hard-constraint-vs-representation-learning tension, and
    is tested as a genuinely different methodology rather than another
    point on the same fixed-weight trade-off curve."""
    torch.manual_seed(seed)

    n_val = max(int(0.05 * len(dataset)), 1)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val],
                                       generator=torch.Generator().manual_seed(seed))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = ModelBundle().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    for epoch in range(n_epochs):
        t0 = time.time()
        if w_stab_end is not None:
            frac = epoch / max(n_epochs - 1, 1)
            w_stab_epoch = w_stab + frac * (w_stab_end - w_stab)
        else:
            w_stab_epoch = w_stab
        train_metrics = train_stage1_epoch(model, train_loader, optimizer, device, w_stab=w_stab_epoch)
        val_metrics = evaluate_stage1(model, val_loader, device, w_stab=w_stab_epoch)
        scheduler.step()
        print(f"{log_prefix} epoch {epoch+1}/{n_epochs} "
              f"train_loss={train_metrics['total']:.6e} val_loss={val_metrics['total']:.6e} "
              f"(data={val_metrics['data']:.4e} stab={val_metrics['stability']:.4e} "
              f"ideal={val_metrics['ideal']:.4e}) ({time.time()-t0:.1f}s)", file=sys.stderr)

        if checkpoint_path is not None and val_metrics["total"] < best_val_loss:
            best_val_loss = val_metrics["total"]
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "val_loss": best_val_loss, "epoch": epoch + 1},
                       checkpoint_path)
            print(f"{log_prefix} new best val_loss={best_val_loss:.6e} -> saved {checkpoint_path}",
                  file=sys.stderr)

    return model


def main(smoke_test: bool = False) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3 if smoke_test else 50)
    parser.add_argument("--batch-size", type=int, default=64 if smoke_test else 4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str,
                         default=str(MODELS_DIR / "stage1_pretrain_best.pt"))
    parser.add_argument("--w-stab", type=float, default=1.0, dest="w_stab")
    parser.add_argument("--smoke-test", action="store_true")
    args, _ = parser.parse_known_args()
    smoke_test = smoke_test or args.smoke_test

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train_stage1] device={device}", file=sys.stderr)

    print("[train_stage1] Loading dataset (this reads the full 1.5M-point HDF5 into memory)...",
          file=sys.stderr)
    t0 = time.time()
    dataset = SyntheticPRDataset()
    print(f"[train_stage1] Loaded {len(dataset)} points in {time.time()-t0:.1f}s", file=sys.stderr)

    if smoke_test:
        dataset = torch.utils.data.Subset(dataset, list(range(2000)))
        print(f"[train_stage1] SMOKE TEST: using {len(dataset)}-point subset", file=sys.stderr)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    t0 = time.time()
    train_stage1(dataset, device, args.epochs, args.batch_size, args.lr, args.weight_decay,
                 args.seed, checkpoint_path, w_stab=args.w_stab)
    print(f"[train_stage1] TOTAL TIME {time.time()-t0:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    smoke = "--smoke-test" in sys.argv
    raise SystemExit(main(smoke_test=smoke))
