"""
Milestone 2b: SMILES -> PyTorch Geometric graph featurizer.

Produces 26-dim node features / 10-dim edge features matching
02-methodology/methodology-report.md exactly.

CRITICAL DESIGN DECISION (verified empirically 2026-07-08, see
decisions.log): molecules are kept in RDKit's DEFAULT implicit-hydrogen
representation - Chem.AddHs() is deliberately NOT called. Explicit
hydrogens would silently break two of the eight node-feature categories
across the entire dataset:

  - "Coordination Degree" (atom.GetDegree()) is meant to capture
    heavy-atom-only connectivity - e.g. neopentane's quaternary carbon
    (degree=4, bonded to 4 heavy atoms) vs. its terminal methyl carbons
    (degree=1). This is the ENTIRE stated reason neopentane was chosen
    as a held-out test case ("test quaternary carbon branching" - see
    the scientific-interview transcript). Verified directly: with
    Chem.AddHs(), ALL FIVE of neopentane's carbons show degree=4
    uniformly (every carbon has 4 explicit neighbors regardless of
    whether they're heavy atoms or hydrogens) - completely destroying
    the quaternary-vs-terminal distinction the test depends on.
  - "Implicit Hydrogen Count" (atom.GetTotalNumHs()) becomes permanently
    zero for every atom once hydrogens are explicit (there is no
    "implicit" H left to count) - the entire feature category goes dead.

Bond stereochemistry (E/Z) is correctly assigned by plain
Chem.MolFromSmiles() with no extra calls - verified directly against
cis-2-butene ("C/C=C\\C" -> STEREOZ) and trans-2-butene ("C/C=C/C" ->
STEREOE).
"""

from __future__ import annotations

import torch
from rdkit import Chem
from torch_geometric.data import Data

ELEMENTS = ["H", "C", "F", "Cl"]
DEGREES = [0, 1, 2, 3, 4]
CHARGES = [-1, 0, 1]
HYBRIDIZATIONS = [
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
]
CHIRAL_TAGS = [
    Chem.ChiralType.CHI_UNSPECIFIED,
    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.ChiralType.CHI_OTHER,
]
BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
BOND_STEREOS = [Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOANY]

NODE_DIM = 26  # 4+5+3+4+1+1+4+4
EDGE_DIM = 10  # 4+1+1+4


def one_hot_encode(value, choices: list) -> list[float]:
    encoding = [0.0] * len(choices)
    if value in choices:
        encoding[choices.index(value)] = 1.0
    return encoding


def molecule_to_graph(smiles_str: str) -> Data:
    """Parses a SMILES string (implicit-H representation - see module
    docstring for why AddHs is deliberately NOT used) into a PyG Data
    object with 26-dim node features and 10-dim edge features."""
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        raise ValueError(f"SMILES string could not be parsed: {smiles_str}")

    node_features = []
    for atom in mol.GetAtoms():
        f_symbol = one_hot_encode(atom.GetSymbol(), ELEMENTS)
        f_degree = one_hot_encode(atom.GetDegree(), DEGREES)
        f_charge = one_hot_encode(atom.GetFormalCharge(), CHARGES)
        f_hybrid = one_hot_encode(atom.GetHybridization(), HYBRIDIZATIONS)
        f_aromatic = [1.0 if atom.GetIsAromatic() else 0.0]
        f_ring = [1.0 if atom.IsInRing() else 0.0]
        f_num_h = one_hot_encode(atom.GetTotalNumHs(), [0, 1, 2, 3])
        f_chiral = one_hot_encode(atom.GetChiralTag(), CHIRAL_TAGS)
        feat = f_symbol + f_degree + f_charge + f_hybrid + f_aromatic + f_ring + f_num_h + f_chiral
        assert len(feat) == NODE_DIM, f"node feature dim mismatch: {len(feat)} != {NODE_DIM}"
        node_features.append(feat)

    x = torch.tensor(node_features, dtype=torch.float32)

    edge_indices, edge_attributes = [], []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f_type = one_hot_encode(bond.GetBondType(), BOND_TYPES)
        f_conj = [1.0 if bond.GetIsConjugated() else 0.0]
        f_ring = [1.0 if bond.IsInRing() else 0.0]
        f_stereo = one_hot_encode(bond.GetStereo(), BOND_STEREOS)
        edge_feat = f_type + f_conj + f_ring + f_stereo
        assert len(edge_feat) == EDGE_DIM, f"edge feature dim mismatch: {len(edge_feat)} != {EDGE_DIM}"

        edge_indices.append([u, v])
        edge_attributes.append(edge_feat)
        edge_indices.append([v, u])
        edge_attributes.append(edge_feat)

    if len(edge_indices) == 0:
        # monatomic species (e.g. would apply to noble gases - none in the
        # current H/C/F/Cl roster, but handled for robustness)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_DIM), dtype=torch.float32)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attributes, dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def prepare_mixture_graphs(smiles_1: str, smiles_2: str | None) -> tuple[Data, Data]:
    """For pure fluids (smiles_2 is None/empty), the second graph is a
    copy of the first. This is mathematically safe, not just a
    convenient placeholder: in UnifiedNeuralEoS.compute_helmholtz_potential,
    a_res = z1*a_1 + z2*a_2 + z1*z2*a_mix - at z2=0 (pure fluid 1), both
    the a_2 term and the mixture cross term are multiplied by exactly
    zero regardless of what g2 actually is, so using a dummy copy
    introduces no error (verified: this is the same pure-component-limit
    guarantee established for the PR closed-form potential in Milestone 1,
    now inherited by the neural version through the identical z1/z2
    prefactor structure)."""
    g1 = molecule_to_graph(smiles_1)
    if not smiles_2:
        g2 = molecule_to_graph(smiles_1)
    else:
        g2 = molecule_to_graph(smiles_2)
    return g1, g2
