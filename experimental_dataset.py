"""
Milestone 3b: experimental dataset loader (Stage 2 fine-tuning).

Unifies pure_saturation and binary_vle from experimental_vle.sqlite into
one "binary-view" table: pure-fluid rows get x=y=[1,0] with a dummy
second-fluid graph (safe by the same z1*z2=0 mechanism established in
rdkit_featurizer.prepare_mixture_graphs - the dummy's contribution is
exactly zeroed, not approximately). This lets Stage 2 use ONE code path
for both pure and binary experimental data rather than two.

IMPORTANT: liquid-phase and vapor-phase compositions (x vs y) are
generally DIFFERENT, so the mixture pseudocritical properties (Tc_mix,
Vc_mix, Pc_mix - all composition-dependent via Lee-Kesler/Kay's rule)
must be computed SEPARATELY for each phase. This means T_r for the
liquid-phase evaluation (T/Tc_mix(x)) differs numerically from T_r for
the vapor-phase evaluation (T/Tc_mix(y)) at the SAME physical
temperature T - both are computed and returned here.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import chemicals
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import _lee_kesler_mixture_batch  # noqa: E402
from rdkit_featurizer import molecule_to_graph  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "data"


def _load_fluid_metadata_with_pc() -> dict[str, dict]:
    import json
    meta = {}
    for path in (DATA_DIR / "training_inchikeys.json", DATA_DIR / "held_out_inchikeys.json"):
        with open(path) as f:
            entries = json.load(f)
        for label, info in entries.items():
            cas = info["cas"]
            m = chemicals.search_chemical(cas)
            meta[label] = {
                "Tc": chemicals.Tc(cas), "Vc": chemicals.Vc(cas), "Pc": chemicals.Pc(cas),
                "omega": chemicals.omega(cas),  # acentric factor - needed by the classical PR
                                                 # baseline's mixing rule (Milestone 4), not by
                                                 # the GNN-PINN pipeline itself
                "smiles": m.smiles,
            }
    return meta


class ExperimentalVLEDataset(Dataset):
    def __init__(self, sqlite_path: Path = DATA_DIR / "experimental_vle.sqlite"):
        super().__init__()
        self.fluid_meta = _load_fluid_metadata_with_pc()

        conn = sqlite3.connect(sqlite_path)
        pure_rows = conn.execute("SELECT fluid, temperature, pressure FROM pure_saturation").fetchall()
        binary_rows = conn.execute(
            "SELECT fluid_held_out, fluid_training, temperature, pressure, x1, y1 "
            "FROM binary_vle WHERE y1 IS NOT NULL"
        ).fetchall()
        conn.close()

        # Unify into one binary-view table: fluid_1, fluid_2 ("" for pure), T, P, x1, y1
        fluid_1, fluid_2, T, P, x1, y1 = [], [], [], [], [], []
        for fluid, temp, pres in pure_rows:
            if fluid not in self.fluid_meta:
                continue
            fluid_1.append(fluid); fluid_2.append("")
            T.append(temp); P.append(pres); x1.append(1.0); y1.append(1.0)
        for f_held, f_train, temp, pres, x1_val, y1_val in binary_rows:
            if f_held not in self.fluid_meta or f_train not in self.fluid_meta:
                continue
            fluid_1.append(f_held); fluid_2.append(f_train)
            T.append(temp); P.append(pres); x1.append(x1_val); y1.append(y1_val)

        self.fluid_1 = np.array(fluid_1)
        self.fluid_2 = np.array(fluid_2)
        self.is_pure = self.fluid_2 == ""
        self.T = np.array(T, dtype=np.float64)
        self.P = np.array(P, dtype=np.float64)
        self.x1 = np.array(x1, dtype=np.float64)
        self.y1 = np.array(y1, dtype=np.float64)

        Tc1 = np.array([self.fluid_meta[f]["Tc"] for f in self.fluid_1])
        Vc1 = np.array([self.fluid_meta[f]["Vc"] for f in self.fluid_1])
        Pc1 = np.array([self.fluid_meta[f]["Pc"] for f in self.fluid_1])
        omega1 = np.array([self.fluid_meta[f]["omega"] for f in self.fluid_1])
        fluid_2_lookup = np.where(self.is_pure, self.fluid_1, self.fluid_2)
        Tc2 = np.array([self.fluid_meta[f]["Tc"] for f in fluid_2_lookup])
        Vc2 = np.array([self.fluid_meta[f]["Vc"] for f in fluid_2_lookup])
        Pc2 = np.array([self.fluid_meta[f]["Pc"] for f in fluid_2_lookup])
        omega2 = np.array([self.fluid_meta[f]["omega"] for f in fluid_2_lookup])
        # Per-component Tc/Pc/omega (as opposed to the composition-MIXED
        # Tc_mix/Vc_mix computed below): needed by the classical PR
        # baseline's own mixing rule (Milestone 4, pr_baseline.py), which
        # takes per-component critical properties and re-mixes them
        # itself rather than consuming an already-mixed pseudocritical.
        self.Tc1, self.Tc2 = Tc1, Tc2
        self.Vc1, self.Vc2 = Vc1, Vc2
        self.Pc1, self.Pc2 = Pc1, Pc2
        self.omega1, self.omega2 = omega1, omega2

        # Separate pseudocritical properties for liquid (x) and vapor (y) compositions
        x2 = 1.0 - self.x1
        Tc_mix_x, Vc_mix_x = _lee_kesler_mixture_batch(self.x1, Tc1, Tc2, Vc1, Vc2, self.is_pure)
        Tc_mix_y, Vc_mix_y = _lee_kesler_mixture_batch(self.y1, Tc1, Tc2, Vc1, Vc2, self.is_pure)
        # Pc_mix: simple Kay's rule (linear mixing) - only used for loss normalization,
        # not the EoS physics itself, so a rough estimate is adequate here.
        Pc_mix_x = self.x1 * Pc1 + x2 * Pc2
        self.Pc_mix_x = Pc_mix_x

        self.T_r_L = self.T / Tc_mix_x
        self.T_r_V = self.T / Tc_mix_y
        self.Vc_mix_x = Vc_mix_x
        self.Vc_mix_y = Vc_mix_y
        self.Tc_mix_x = Tc_mix_x
        self.Tc_mix_y = Tc_mix_y

        unique_fluids = set(self.fluid_1.tolist()) | set(f for f in self.fluid_2.tolist() if f != "")
        self._graph_cache = {label: molecule_to_graph(self.fluid_meta[label]["smiles"]) for label in unique_fluids}

    _ARRAY_FIELDS = ("fluid_1", "fluid_2", "is_pure", "T", "P", "x1", "y1",
                      "Tc1", "Tc2", "Vc1", "Vc2", "Pc1", "Pc2", "omega1", "omega2",
                      "Pc_mix_x", "T_r_L", "T_r_V", "Vc_mix_x", "Vc_mix_y", "Tc_mix_x", "Tc_mix_y")

    def restrict_to_indices(self, idx: "list[int] | np.ndarray") -> "ExperimentalVLEDataset":
        """Filters every per-point array down to `idx`, in that exact
        order, so __getitem__ and every attribute array
        (dataset.fluid_1, dataset.T, ...) stay mutually consistent -
        added 2026-07-27 (peer_review_report.md point 2.1) so evaluation
        scripts that manually track a running batch offset into
        dataset.<array>[offset:offset+bsz] (assuming it lines up with
        DataLoader(dataset, shuffle=False)'s iteration order) continue
        to work unmodified against a held-out-only view: len(self)
        after this call equals len(idx), and __getitem__(i) refers to
        the same row DataLoader position i would have used, just
        restricted to the given rows. Mutates and returns self rather
        than constructing a second dataset object, so the (already
        built) SMILES/graph cache is reused as-is."""
        idx = np.asarray(idx)
        for field in self._ARRAY_FIELDS:
            setattr(self, field, getattr(self, field)[idx])
        return self

    def __len__(self) -> int:
        return len(self.T)

    def __getitem__(self, idx: int) -> dict:
        f1, f2 = self.fluid_1[idx], self.fluid_2[idx]
        g1 = self._graph_cache[f1]
        g2 = self._graph_cache[f1] if self.is_pure[idx] else self._graph_cache[f2]
        return {
            "T_r_L": torch.tensor([self.T_r_L[idx]], dtype=torch.float32),
            "T_r_V": torch.tensor([self.T_r_V[idx]], dtype=torch.float32),
            "T_c_mix_x": torch.tensor([self.Tc_mix_x[idx]], dtype=torch.float32),
            "T_c_mix_y": torch.tensor([self.Tc_mix_y[idx]], dtype=torch.float32),
            "v_c_mix_x": torch.tensor([self.Vc_mix_x[idx]], dtype=torch.float32),
            "v_c_mix_y": torch.tensor([self.Vc_mix_y[idx]], dtype=torch.float32),
            "Pc_mix_x": torch.tensor([self.Pc_mix_x[idx]], dtype=torch.float32),
            "P_exp": torch.tensor([self.P[idx]], dtype=torch.float32),
            "x": torch.tensor([self.x1[idx], 1.0 - self.x1[idx]], dtype=torch.float32),
            "y": torch.tensor([self.y1[idx], 1.0 - self.y1[idx]], dtype=torch.float32),
            "Tc": torch.tensor([self.Tc1[idx], self.Tc2[idx]], dtype=torch.float32),
            "Vc": torch.tensor([self.Vc1[idx], self.Vc2[idx]], dtype=torch.float32),
            "Pc": torch.tensor([self.Pc1[idx], self.Pc2[idx]], dtype=torch.float32),
            "omega": torch.tensor([self.omega1[idx], self.omega2[idx]], dtype=torch.float32),
            "g1": g1, "g2": g2,
        }


def collate_experimental(batch_list: list[dict]) -> dict:
    g1_list = [b["g1"] for b in batch_list]
    g2_list = [b["g2"] for b in batch_list]
    out = {k: torch.stack([b[k] for b in batch_list]) for k in
           ("T_r_L", "T_r_V", "T_c_mix_x", "T_c_mix_y", "v_c_mix_x", "v_c_mix_y",
            "Pc_mix_x", "P_exp", "x", "y", "Tc", "Vc", "Pc", "omega")}
    out["batch_g1"] = Batch.from_data_list(g1_list)
    out["batch_g2"] = Batch.from_data_list(g2_list)
    return out
