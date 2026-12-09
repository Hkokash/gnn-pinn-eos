"""
Data-leakage remediation (2026-07-27, see decisions.log and
06-review/peer_review_report.md point 2.1): the co-author review found
that benchmark_pareto.py, make_diagnostic_figures.py, and every other
evaluation script loaded the FULL, unsplit 900-point ExperimentalVLEDataset,
while train_stage2.py's own 90/10 random_split was used only for its
internal checkpoint selection and was never propagated to any reported
number. This means every "zero-shot" accuracy figure in Section 4.3,
Table 3, and Table 4 was measured partly (810/900 points) on data the
model was directly trained on. Verified directly: benchmark_pareto.py
line ~231 and make_diagnostic_figures.py line ~58 both call
`ExperimentalVLEDataset()` with no split applied at all.

This module is the SINGLE fixed, reproducible partition of the 900 real
experimental points into a TEST split (never touched by any Stage 2
training - not gradient updates, not checkpoint-selection validation)
and a TRAIN+VAL pool (used internally by train_stage2.py exactly as
before). The split is stratified per held-out fluid (fluid_1, which is
always the held-out compound by construction - see
experimental_dataset.py) so every fluid contributes proportionally to
both partitions, rather than risking a fluid with few points landing
entirely on one side by chance.

Fixed at TEST_FRACTION=0.2 with a fixed seed so every training script,
every evaluation script, and the manuscript's reported numbers all
agree on the exact same 180 held-out points, saved once to
03-computation/data/held_out_test_split.json (a list of dataset
indices) rather than recomputed ad hoc by each caller - eliminates any
chance of two scripts silently disagreeing on the split.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experimental_dataset import ExperimentalVLEDataset  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "data"
SPLIT_PATH = DATA_DIR / "held_out_test_split.json"

TEST_FRACTION = 0.2
SPLIT_SEED = 20260727


def build_split(dataset: ExperimentalVLEDataset, test_fraction: float = TEST_FRACTION,
                 seed: int = SPLIT_SEED) -> dict:
    """Per-fluid (fluid_1) stratified split, with whole ISOTHERMS as the
    atomic split unit rather than individual points. An earlier version
    of this split stratified on individual points directly and was
    found (2026-07-27) to fragment make_pxy_figure.py's R152a+n-butane
    313.2 K isotherm down to 5 of its 27 points in the test partition -
    too sparse for a meaningful P-x-y curve. Splitting whole isotherms
    together fixes that AND closes a subtler leakage channel the
    point-level split would otherwise leave open: points on the same
    isotherm share the same two fluids and nearly the same temperature,
    so their liquid/vapor compositions and pressures are highly
    correlated (adjacent points on the same bubble/dew curve) - having
    some of a curve's points in train and others in test would let the
    model interpolate a test point from its train-set neighbors on the
    same curve, the same category of concern the manuscript already
    raises for molecular-identity leakage (Section 3.9), just at the
    isotherm level instead. A group here is (is_pure, fluid_1, fluid_2,
    round(T,1)) - pure-saturation points and binary points at a shared
    temperature both fall into a natural group; a group with no shared
    temperature neighbor is simply a group of size 1."""
    rng = np.random.default_rng(seed)
    T_round = np.round(dataset.T, 1)
    group_key = list(zip(dataset.is_pure.tolist(), dataset.fluid_1.tolist(),
                          dataset.fluid_2.tolist(), T_round.tolist()))

    test_idx: list[int] = []
    train_idx: list[int] = []
    for fluid in sorted(set(dataset.fluid_1.tolist())):
        fluid_rows = np.where(dataset.fluid_1 == fluid)[0]
        # group fluid_rows by their (is_pure, fluid_1, fluid_2, T) key
        groups: dict[tuple, list[int]] = {}
        for i in fluid_rows:
            groups.setdefault(group_key[i], []).append(int(i))
        group_list = list(groups.values())
        order = rng.permutation(len(group_list))
        n_fluid_points = len(fluid_rows)
        target_n_test = max(1, int(round(n_fluid_points * test_fraction)))

        fluid_test: list[int] = []
        fluid_train: list[int] = []
        for gi in order:
            members = group_list[gi]
            if len(fluid_test) < target_n_test:
                fluid_test.extend(members)
            else:
                fluid_train.extend(members)
        test_idx.extend(fluid_test)
        train_idx.extend(fluid_train)
    test_idx.sort()
    train_idx.sort()
    return {"test_fraction": test_fraction, "seed": seed, "split_unit": "isotherm_group",
            "n_total": len(dataset), "n_test": len(test_idx), "n_train_val": len(train_idx),
            "test_idx": test_idx, "train_val_idx": train_idx}


def load_or_build_split() -> dict:
    if SPLIT_PATH.exists():
        with open(SPLIT_PATH) as f:
            return json.load(f)
    dataset = ExperimentalVLEDataset()
    split = build_split(dataset)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_PATH, "w") as f:
        json.dump(split, f, indent=2)
    return split


def restrict_dataset_to_test(dataset: ExperimentalVLEDataset) -> ExperimentalVLEDataset:
    """The single, canonical held-out-test view of the 900-point
    experimental dataset - every evaluation/figure script that reports a
    number in the manuscript (benchmark_pareto.py, make_diagnostic_figures.py,
    compute_branch_bifurcation.py, analyze_per_fluid_generalization.py,
    the parity/pxy/marker-alternative figure scripts, etc.) should call
    this on its freshly-constructed ExperimentalVLEDataset() rather than
    evaluating on the full, unsplit 900 points - see module docstring
    for why this matters. Mutates `dataset` in place via
    ExperimentalVLEDataset.restrict_to_indices and returns it, so every
    existing script's `dataset.<array>[idx:idx+bsz]`-style bookkeeping
    (assumed to line up with a shuffle=False DataLoader) continues to
    work unmodified against the smaller, held-out-only view."""
    split = load_or_build_split()
    return dataset.restrict_to_indices(split["test_idx"])


if __name__ == "__main__":
    ds = ExperimentalVLEDataset()
    split = build_split(ds)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_PATH, "w") as f:
        json.dump(split, f, indent=2)
    print(f"[held_out_split] wrote {SPLIT_PATH}: "
          f"{split['n_train_val']} train_val / {split['n_test']} test (of {split['n_total']})")
    for fluid in sorted(set(ds.fluid_1.tolist())):
        idx = np.where(ds.fluid_1 == fluid)[0]
        n_test_f = len(set(idx.tolist()) & set(split["test_idx"]))
        print(f"  {fluid}: {len(idx)} total, {n_test_f} test, {len(idx) - n_test_f} train_val")
