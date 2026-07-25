"""
Milestone 4: shared batch-sampling utility for the three benchmarking
scripts (benchmark_throughput.py, benchmark_convergence.py,
benchmark_pareto.py). Written once here rather than duplicated three
times, since all three need the same thing: real synthetic-dataset
conditions (T_r, v_r, z, T_c_mix, v_c_mix, molecular graphs - already
validated in Milestone 3) PLUS the ABSOLUTE (T, P, per-component Tc,
Pc, omega) values the classical PR baseline needs but
dataset.SyntheticPRDataset never stores, because Stage 1/2 training
only ever needs REDUCED quantities.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chemicals
import h5py
import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SyntheticPRDataset  # noqa: E402
from flash_proxy import DirectVolumeProxy  # noqa: E402
from train_stage1 import MODELS_DIR, ModelBundle  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "data"


def load_trained_single_model(device: str, log_prefix: str = "[benchmark]") -> tuple[ModelBundle, DirectVolumeProxy]:
    """Loads the real converged single-model checkpoints - added
    2026-07-11 (Milestone 5, see decisions.log): benchmark_throughput.py
    and benchmark_convergence.py predate Stage 1/2 having any checkpoint
    at all (Milestone 4), so they always used freshly-initialized
    weights. Now that trained checkpoints exist, comparing a TRAINED K=5
    ensemble against an UNTRAINED single-model baseline would be a
    meaningless comparison - shared here (not duplicated in both
    scripts) so both load the same converged weights used everywhere
    else. Falls back to untrained weights with a loud warning if not
    found, so these scripts still run standalone for mechanics testing."""
    model = ModelBundle().to(device).eval()
    proxy = DirectVolumeProxy().to(device).eval()
    stage1_ckpt = MODELS_DIR / "stage1_pretrain_best.pt"
    stage2_ckpt = MODELS_DIR / "stage2_finetune_best.pt"
    proxy_ckpt = MODELS_DIR / "proxy_best.pt"
    if stage2_ckpt.exists():
        ckpt = torch.load(stage2_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        proxy.load_state_dict(ckpt["proxy"])
        print(f"{log_prefix} loaded trained single model from {stage2_ckpt}", file=sys.stderr)
    elif stage1_ckpt.exists():
        ckpt = torch.load(stage1_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        if proxy_ckpt.exists():
            proxy.load_state_dict(torch.load(proxy_ckpt, map_location=device)["proxy"])
        print(f"{log_prefix} loaded trained Stage-1-only model from {stage1_ckpt}", file=sys.stderr)
    else:
        print(f"{log_prefix} WARNING: no trained checkpoint found - using UNTRAINED single-model weights",
              file=sys.stderr)
    return model, proxy


def load_fluid_metadata_full() -> dict[str, dict]:
    """Per-fluid Tc, Pc, omega - dataset.py's own _load_fluid_metadata
    only loads Tc/Vc/smiles (all Stage 1 training needs); the classical
    PR baseline additionally needs Pc and the acentric factor omega."""
    meta = {}
    for path in (DATA_DIR / "training_inchikeys.json", DATA_DIR / "held_out_inchikeys.json"):
        with open(path) as f:
            entries = json.load(f)
        for label, info in entries.items():
            cas = info["cas"]
            meta[label] = {"Tc": chemicals.Tc(cas), "Pc": chemicals.Pc(cas), "omega": chemicals.omega(cas)}
    return meta


class BenchmarkBatchSource:
    """Samples batches, by explicit index, from the real (already
    validated) synthetic PR dataset - attaching absolute (T, P, Tc, Pc,
    omega) alongside the reduced quantities the GNN-PINN pipeline
    consumes, both drawn from the SAME underlying points, so the two
    methods being benchmarked always see identical physical conditions."""

    def __init__(self, device: str):
        self.device = device
        self.dataset = SyntheticPRDataset()
        with h5py.File(DATA_DIR / "synthetic_pr.h5", "r") as f:
            self.P_all = f["P"][:]
            self.T_all = f["T"][:]
        self.fluid_meta_full = load_fluid_metadata_full()
        self.n = len(self.dataset)

    def sample(self, batch_size: int, seed: int | None = None) -> dict:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, self.n, size=batch_size)
        return self.materialize(idx)

    def sample_near_critical(self, batch_size: int, seed: int | None = None,
                              lo: float = 0.9, hi: float = 1.1) -> dict:
        """Stress-test batch concentrated near T_r in [lo, hi] - the
        near-critical region where PR cubic root-finding is most
        numerically delicate (discriminant near zero, near-degenerate
        roots), used by benchmark_convergence.py's robustness sweep."""
        rng = np.random.default_rng(seed)
        candidates = np.where((self.dataset.T_r > lo) & (self.dataset.T_r < hi))[0]
        if len(candidates) == 0:
            candidates = np.arange(self.n)
        idx = rng.choice(candidates, size=batch_size, replace=len(candidates) < batch_size)
        return self.materialize(idx)

    def materialize(self, idx: np.ndarray) -> dict:
        idx = np.asarray(idx)
        items = [self.dataset[int(i)] for i in idx]
        g1_list = [it["g1"] for it in items]
        g2_list = [it["g2"] for it in items]

        f1 = self.dataset.fluid_1[idx]
        f2_lookup = np.where(self.dataset.is_pure[idx], f1, self.dataset.fluid_2[idx])
        Tc = np.stack([[self.fluid_meta_full[a]["Tc"], self.fluid_meta_full[b]["Tc"]]
                       for a, b in zip(f1, f2_lookup)])
        Pc = np.stack([[self.fluid_meta_full[a]["Pc"], self.fluid_meta_full[b]["Pc"]]
                       for a, b in zip(f1, f2_lookup)])
        omega = np.stack([[self.fluid_meta_full[a]["omega"], self.fluid_meta_full[b]["omega"]]
                          for a, b in zip(f1, f2_lookup)])

        d = self.device
        return {
            "T_r": torch.stack([it["T_r"] for it in items]).to(d),
            "v_r": torch.stack([it["v_r"] for it in items]).to(d),
            "z": torch.stack([it["z"] for it in items]).to(d),
            "T_c_mix": torch.stack([it["T_c_mix"] for it in items]).to(d),
            "v_c_mix": torch.stack([it["v_c_mix"] for it in items]).to(d),
            "T_abs": torch.tensor(self.T_all[idx], dtype=torch.float32).unsqueeze(1).to(d),
            "P_abs": torch.tensor(self.P_all[idx], dtype=torch.float32).unsqueeze(1).to(d),
            "Tc": torch.tensor(Tc, dtype=torch.float32).to(d),
            "Pc": torch.tensor(Pc, dtype=torch.float32).to(d),
            "omega": torch.tensor(omega, dtype=torch.float32).to(d),
            "batch_g1": Batch.from_data_list(g1_list).to(d),
            "batch_g2": Batch.from_data_list(g2_list).to(d),
        }
