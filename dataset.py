"""
Milestone 3: PyTorch Dataset/DataLoader for the synthetic PR dataset.

REWRITTEN (2026-07-08, see decisions.log) from the PI's original sketch,
which assumed an HDF5 layout of one group per data point with T_r/v_r/
smiles_1/smiles_2 already stored. The actual file produced by Milestone 1a
(03-computation/data/synthetic_pr.h5) is a flat columnar layout - top-level
datasets T, v, z1, a_res, Z, ln_phi, fluid_1, fluid_2, is_single_phase,
each of length 1.5M - with ABSOLUTE T/v (not reduced) and fluid LABEL
strings (not SMILES). This class matches the real file instead.

Efficiency note: there are only 56 unique training fluids but 1.5M data
points. Molecular graphs are featurized ONCE per unique fluid and cached
(not re-run through RDKit per __getitem__ call, which would be 1.5M
redundant RDKit calls for the same ~56 molecules). T_r/v_r are computed
once for the whole dataset (vectorized) in __init__, not per-item.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chemicals
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rdkit_featurizer import molecule_to_graph  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "data"
R_GAS = 8.31446261815324


def _load_fluid_metadata() -> dict[str, dict]:
    """Tc, Vc, SMILES for every training + held-out fluid, keyed by the
    same label strings stored in the HDF5 file's fluid_1/fluid_2 columns."""
    meta = {}
    for path in (DATA_DIR / "training_inchikeys.json", DATA_DIR / "held_out_inchikeys.json"):
        with open(path) as f:
            entries = json.load(f)
        for label, info in entries.items():
            cas = info["cas"]
            m = chemicals.search_chemical(cas)
            meta[label] = {"Tc": chemicals.Tc(cas), "Vc": chemicals.Vc(cas), "smiles": m.smiles}
    return meta


def _lee_kesler_mixture_batch(z1: np.ndarray, Tc1: np.ndarray, Tc2: np.ndarray,
                               Vc1: np.ndarray, Vc2: np.ndarray, is_pure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Lee-Kesler Tc_mix/Vc_mix for a batch of binary points;
    for pure points (is_pure=True), just returns that fluid's own Tc/Vc -
    matches generate_synthetic_data.py's lee_kesler_mixture_critical_batch,
    specialized to the 2-component case with explicit z1/z2=1-z1."""
    z2 = 1.0 - z1
    w11 = (2 * Vc1 ** (1 / 3)) ** 3
    w22 = (2 * Vc2 ** (1 / 3)) ** 3
    w12 = (Vc1 ** (1 / 3) + Vc2 ** (1 / 3)) ** 3
    Vc_mix = 0.125 * (z1 * z1 * w11 + z2 * z2 * w22 + 2 * z1 * z2 * w12)
    Tc_mix = (1.0 / (8.0 * Vc_mix)) * (
        z1 * z1 * w11 * Tc1 + z2 * z2 * w22 * Tc2 + 2 * z1 * z2 * w12 * np.sqrt(Tc1 * Tc2)
    )
    Tc_mix = np.where(is_pure, Tc1, Tc_mix)
    Vc_mix = np.where(is_pure, Vc1, Vc_mix)
    return Tc_mix, Vc_mix


class SyntheticPRDataset(Dataset):
    def __init__(self, h5_path: Path = DATA_DIR / "synthetic_pr.h5"):
        super().__init__()
        self.fluid_meta = _load_fluid_metadata()

        with h5py.File(h5_path, "r") as f:
            self.T = f["T"][:]
            self.v = f["v"][:]
            self.z1 = f["z1"][:]
            self.a_res_gt = f["a_res"][:]
            self.Z_gt = f["Z"][:]
            self.ln_phi_gt = f["ln_phi"][:]
            self.is_single_phase = f["is_single_phase"][:]
            fluid_1_raw = [x.decode() if isinstance(x, bytes) else x for x in f["fluid_1"][:]]
            fluid_2_raw = [x.decode() if isinstance(x, bytes) else x for x in f["fluid_2"][:]]

        self.fluid_1 = np.array(fluid_1_raw)
        self.fluid_2 = np.array(fluid_2_raw)
        self.is_pure = self.fluid_2 == ""

        Tc1 = np.array([self.fluid_meta[f1]["Tc"] for f1 in self.fluid_1])
        Vc1 = np.array([self.fluid_meta[f1]["Vc"] for f1 in self.fluid_1])
        # for pure rows fluid_2 is "" (not a valid lookup key) - substitute fluid_1 as a
        # harmless placeholder since Tc2/Vc2 are masked out by is_pure in the mixture formula
        fluid_2_lookup = np.where(self.is_pure, self.fluid_1, self.fluid_2)
        Tc2 = np.array([self.fluid_meta[f2]["Tc"] for f2 in fluid_2_lookup])
        Vc2 = np.array([self.fluid_meta[f2]["Vc"] for f2 in fluid_2_lookup])

        self.Tc_mix, self.Vc_mix = _lee_kesler_mixture_batch(self.z1, Tc1, Tc2, Vc1, Vc2, self.is_pure)
        self.T_r = self.T / self.Tc_mix
        self.v_r = self.v / self.Vc_mix

        # Featurize each UNIQUE fluid once (56 molecules, not 1.5M redundant calls)
        unique_fluids = set(self.fluid_1.tolist()) | set(f for f in self.fluid_2.tolist() if f != "")
        self._graph_cache: dict[str, Data] = {
            label: molecule_to_graph(self.fluid_meta[label]["smiles"]) for label in unique_fluids
        }

    def __len__(self) -> int:
        return len(self.T)

    def __getitem__(self, idx: int) -> dict:
        f1, f2 = self.fluid_1[idx], self.fluid_2[idx]
        g1 = self._graph_cache[f1]
        g2 = self._graph_cache[f1] if self.is_pure[idx] else self._graph_cache[f2]
        z2 = 0.0 if self.is_pure[idx] else 1.0 - self.z1[idx]
        return {
            "T_r": torch.tensor([self.T_r[idx]], dtype=torch.float32),
            "v_r": torch.tensor([self.v_r[idx]], dtype=torch.float32),
            "z": torch.tensor([self.z1[idx], z2], dtype=torch.float32),
            "a_res_gt": torch.tensor([self.a_res_gt[idx]], dtype=torch.float32),
            "Z_gt": torch.tensor([self.Z_gt[idx]], dtype=torch.float32),
            "ln_phi_gt": torch.tensor(self.ln_phi_gt[idx], dtype=torch.float32),
            "is_single_phase": torch.tensor([self.is_single_phase[idx]], dtype=torch.bool),
            "T_c_mix": torch.tensor([self.Tc_mix[idx]], dtype=torch.float32),
            "v_c_mix": torch.tensor([self.Vc_mix[idx]], dtype=torch.float32),
            "g1": g1, "g2": g2,
        }


def collate_fn(batch_list: list[dict]) -> dict:
    g1_list = [item["g1"] for item in batch_list]
    g2_list = [item["g2"] for item in batch_list]
    return {
        "T_r": torch.stack([b["T_r"] for b in batch_list]),
        "v_r": torch.stack([b["v_r"] for b in batch_list]),
        "z": torch.stack([b["z"] for b in batch_list]),
        "a_res_gt": torch.stack([b["a_res_gt"] for b in batch_list]),
        "Z_gt": torch.stack([b["Z_gt"] for b in batch_list]),
        "ln_phi_gt": torch.stack([b["ln_phi_gt"] for b in batch_list]),
        "is_single_phase": torch.stack([b["is_single_phase"] for b in batch_list]),
        "T_c_mix": torch.stack([b["T_c_mix"] for b in batch_list]),
        "v_c_mix": torch.stack([b["v_c_mix"] for b in batch_list]),
        "batch_g1": Batch.from_data_list(g1_list),
        "batch_g2": Batch.from_data_list(g2_list),
    }
