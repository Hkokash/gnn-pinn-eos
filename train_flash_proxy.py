"""
Milestone 3b/5: Direct Flash Proxy training.

Trains DirectVolumeProxy to predict initial (log) reduced-volume guesses
from (T_r, "P_r", z, h_1, h_2), inverting the already-generated Stage 1
synthetic dataset's (T_r, v_r, z) -> P mapping - no new data generation.

NOTE on "P_r": a true reduced pressure P_r = P/P_c_mix would require
P_c_mix, which is not currently plumbed through this pipeline's dataset
(only T_c_mix/v_c_mix are - see dataset.py). Using log(P) [Pa] directly
as the numerically-conditioned input feature instead - P spans many
orders of magnitude across the sampled range, so log-scaling serves the
same numerical-conditioning purpose reduction would, without requiring
a new P_c_mix computation. This is a pragmatic substitution, not a
physically essential one: the proxy only needs to produce a reasonable
INITIAL GUESS for the Newton corrector, not a exact physical quantity.

The GNN is used as a FIXED feature extractor here (not jointly trained
with the proxy). UPDATED (2026-07-09, Milestone 5, see decisions.log):
now loads the TRAINED Stage 1 GNN checkpoint by default (--gnn-checkpoint,
defaults to stage1_pretrain_best.pt) rather than an untrained GNN - the
original smoke-test-era version used fresh random GNN weights, which was
explicitly flagged at the time as "fine for validating training
mechanics but won't produce meaningful physical embeddings until Stage 1
has actually been trained." Falls back to untrained weights with a loud
warning if no checkpoint is found, so this is still runnable standalone
for mechanics testing.

Adds a real validation loop and best-checkpoint saving (proxy_best.pt),
matching the pattern established in train_stage1.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SyntheticPRDataset, collate_fn  # noqa: E402
from flash_proxy import DirectVolumeProxy  # noqa: E402
from gnn_encoder import GNNEncoder  # noqa: E402
from losses import proxy_branch_loss  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "models"
DATA_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "data"


class _WithP(torch.utils.data.Dataset):
    """Stashes raw P (Pa) onto dataset items - Stage 1's own dataset
    class doesn't expose it (Stage 1 only needs Z_gt/a_res_gt/ln_phi_gt),
    but the proxy needs to invert (T_r,v_r,z)->P into (T_r,P,z)->v_r."""

    def __init__(self, base, P_all):
        self.base, self.P_all = base, P_all

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        item["_P_gt"] = torch.tensor([self.P_all[idx]], dtype=torch.float32)
        return item


def collate_with_p(batch_list):
    out = collate_fn(batch_list)
    out["_P_gt"] = torch.stack([b["_P_gt"] for b in batch_list])
    return out


def train_proxy_epoch(gnn, proxy, dataloader, optimizer, device) -> float:
    proxy.train()
    total_loss = 0.0
    n_batches = 0
    for batch in dataloader:
        optimizer.zero_grad()
        T_r = batch["T_r"].to(device)
        v_r_gt = batch["v_r"].to(device)
        z = batch["z"].to(device)
        batch_g1 = batch["batch_g1"].to(device)
        batch_g2 = batch["batch_g2"].to(device)

        with torch.no_grad():  # GNN is a fixed feature extractor for this auxiliary task
            h_1 = gnn(batch_g1.x, batch_g1.edge_index, batch_g1.edge_attr, batch_g1.batch)
            h_2 = gnn(batch_g2.x, batch_g2.edge_index, batch_g2.edge_attr, batch_g2.batch)

        log_P = torch.log(batch["_P_gt"].to(device).clamp(min=1.0))
        v_r_L_pred, v_r_V_pred = proxy(T_r, log_P, z, h_1, h_2)

        # Branch-splitting: v_r < 1 (denser than critical) trains the
        # liquid head, v_r >= 1 trains the vapor head - see
        # losses.proxy_branch_loss docstring for the v_r-vs-1.0 threshold
        # (corrected from the originally-proposed v_r/b_mix<3.0, which
        # was off by 25-30% from Peng-Robinson's actual Vc/b ratio).
        loss = proxy_branch_loss(torch.log(v_r_L_pred), torch.log(v_r_V_pred), v_r_gt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proxy.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches


@torch.no_grad()
def evaluate_proxy(gnn, proxy, dataloader, device) -> float:
    proxy.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in dataloader:
        T_r = batch["T_r"].to(device)
        v_r_gt = batch["v_r"].to(device)
        z = batch["z"].to(device)
        batch_g1 = batch["batch_g1"].to(device)
        batch_g2 = batch["batch_g2"].to(device)

        h_1 = gnn(batch_g1.x, batch_g1.edge_index, batch_g1.edge_attr, batch_g1.batch)
        h_2 = gnn(batch_g2.x, batch_g2.edge_index, batch_g2.edge_attr, batch_g2.batch)
        log_P = torch.log(batch["_P_gt"].to(device).clamp(min=1.0))
        v_r_L_pred, v_r_V_pred = proxy(T_r, log_P, z, h_1, h_2)
        loss = proxy_branch_loss(torch.log(v_r_L_pred), torch.log(v_r_V_pred), v_r_gt)
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches


def main(smoke_test: bool = False) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3 if smoke_test else 20)
    parser.add_argument("--batch-size", type=int, default=64 if smoke_test else 4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gnn-checkpoint", type=str, default=str(MODELS_DIR / "stage1_pretrain_best.pt"))
    parser.add_argument("--checkpoint", type=str, default=str(MODELS_DIR / "proxy_best.pt"))
    parser.add_argument("--smoke-test", action="store_true")
    args, _ = parser.parse_known_args()
    smoke_test = smoke_test or args.smoke_test

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train_flash_proxy] device={device}", file=sys.stderr)

    dataset = SyntheticPRDataset()
    with h5py.File(DATA_DIR / "synthetic_pr.h5", "r") as f:
        P_all = f["P"][:]

    full_dataset = _WithP(dataset, P_all)
    if smoke_test:
        full_dataset = torch.utils.data.Subset(full_dataset, list(range(2000)))

    n_val = max(int(0.05 * len(full_dataset)), 1)
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(full_dataset, [n_train, n_val],
                                       generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_with_p)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_with_p)

    gnn = GNNEncoder().to(device)
    gnn_ckpt_path = Path(args.gnn_checkpoint)
    if gnn_ckpt_path.exists():
        ckpt = torch.load(gnn_ckpt_path, map_location=device)
        gnn_state = {k[len("gnn."):]: v for k, v in ckpt["model"].items() if k.startswith("gnn.")}
        gnn.load_state_dict(gnn_state)
        print(f"[train_flash_proxy] loaded TRAINED GNN weights from {gnn_ckpt_path} "
              f"(stage1 val_loss={ckpt.get('val_loss', 'unknown')})", file=sys.stderr)
    else:
        print(f"[train_flash_proxy] WARNING: {gnn_ckpt_path} not found - using UNTRAINED GNN weights. "
              f"This validates proxy training mechanics only; run train_stage1.py first for a real proxy.",
              file=sys.stderr)
    gnn.eval()

    proxy = DirectVolumeProxy().to(device)
    optimizer = torch.optim.AdamW(proxy.parameters(), lr=args.lr, weight_decay=1e-4)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else None
    best_val_loss = float("inf")
    t_start = time.time()
    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss = train_proxy_epoch(gnn, proxy, train_loader, optimizer, device)
        val_loss = evaluate_proxy(gnn, proxy, val_loader, device)
        print(f"[train_flash_proxy] epoch {epoch+1}/{args.epochs} "
              f"train_loss={train_loss:.6e} val_loss={val_loss:.6e} ({time.time()-t0:.1f}s)",
              file=sys.stderr)
        if checkpoint_path is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"proxy": proxy.state_dict(), "val_loss": best_val_loss, "epoch": epoch + 1},
                       checkpoint_path)
            print(f"[train_flash_proxy] new best val_loss={best_val_loss:.6e} -> saved {checkpoint_path}",
                  file=sys.stderr)
    print(f"[train_flash_proxy] TOTAL TIME {time.time()-t_start:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    smoke = "--smoke-test" in sys.argv
    raise SystemExit(main(smoke_test=smoke))
