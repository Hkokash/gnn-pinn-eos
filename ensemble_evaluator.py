"""
Milestone 5/4: K=5 deep-ensemble evaluation wrapper.

Loads the K=5 trained ensemble members (03-computation/models/ensemble/
member_{k}.pt, each bundling {model, proxy} state dicts - see
train_ensemble.py) and runs the SAME already-validated, single-source-
of-truth per-member pipeline (member.gnn -> member.gsml -> [proxy +
solve_volume_1step for experimental-style evaluation, OR an externally-
given v_r for synthetic-style evaluation] -> member.eos.forward_properties)
for all K members, then aggregates the ensemble mean and epistemic
standard deviation.

CORRECTED (2026-07-11, see decisions.log) from the PI's proposed sketch,
which had several interface mismatches with the actual codebase:
  - Checkpoint dict key is "model" (see train_stage1.py/train_stage2.py's
    torch.save calls), not "model_state_dict"; the proxy state dict
    ("proxy" key) was not loaded at all in the proposed sketch, even
    though every member's OWN proxy is needed to self-consistently
    solve for v_r at a target experimental pressure - a shared v_r
    across all 5 members (as the sketch's single-v_r
    forward_ensemble_properties signature implied) is only valid when
    v_r is EXTERNALLY GIVEN (the synthetic-dataset benchmarks), not for
    the experimental Pareto evaluation, where each member's potential
    surface implies a DIFFERENT correct volume for the same target P.
  - ModelBundle (train_stage1.py) does not itself have
    compute_helmholtz_potential/forward_properties methods - those are
    on ModelBundle.eos (a UnifiedNeuralEoS instance). Calling
    member.compute_helmholtz_potential(...) as proposed raises
    AttributeError.
  - The proposed signature accepted "P_c_mix" - this exact mistake
    (P_c_mix where v_c_mix is required to convert reduced Z back to
    absolute P) was already made and corrected once before, in
    Milestone 3's original architecture sketch (see decisions.log,
    2026-07-08 00:07) - not repeated here.
  - ln_phi_k was referenced but never computed in the proposed sketch
    ("# [Derive ln_phi_k ...]"). Rather than hand-derive a THIRD copy of
    the ln_phi formula inside this wrapper, this module calls
    member.eos.forward_properties(...) directly per member - the
    established single source of truth for {a_res, Z, P, ln_phi,
    dP_dv_r} - so there is still exactly one implementation of this
    physics, not two (or three) that could silently drift apart.
  - GNNEncoder.forward takes (x, edge_index, edge_attr, batch) as four
    separate positional tensors (established throughout this codebase),
    not a single PyG Batch object; the proposed
    member.gnn(batch['g1']) call would fail on both the wrong key
    (collate_experimental produces "batch_g1"/"batch_g2", not "g1"/"g2")
    and the wrong call signature.
  - Evaluation methods here are deliberately NOT wrapped in
    torch.no_grad() - see benchmark_throughput.py's _time_it docstring:
    compute_pressure_and_derivative/forward_properties need grad
    tracking enabled internally (a double-backward trick) even at
    inference time, since nothing here ever calls .backward() anyway.
  - No custom .to(device) override is needed/added: self.models and
    self.proxies are registered as nn.ModuleList, so the inherited
    nn.Module.to() already recurses through every submodule's
    parameters correctly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flash_proxy import DirectVolumeProxy, solve_volume_1step, solve_volume_nstep  # noqa: E402
from train_stage1 import ModelBundle  # noqa: E402

MODELS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "models"
ENSEMBLE_DIR = MODELS_DIR / "ensemble"
K_MEMBERS = 5


class EnsembleNeuralEoS(nn.Module):
    """Loads K trained {model, proxy} ensemble members and runs the same
    per-member pipeline used everywhere else in this project (never a
    hand-rolled duplicate), aggregating ensemble mean/std afterward."""

    def __init__(self, ensemble_dir: Path = ENSEMBLE_DIR, K: int = K_MEMBERS):
        super().__init__()
        self.K = K
        self.models = nn.ModuleList()
        self.proxies = nn.ModuleList()
        for k in range(K):
            ckpt_path = ensemble_dir / f"member_{k}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Ensemble member checkpoint not found: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location="cpu")
            model = ModelBundle()
            model.load_state_dict(ckpt["model"])
            proxy = DirectVolumeProxy()
            proxy.load_state_dict(ckpt["proxy"])
            self.models.append(model)
            self.proxies.append(proxy)
        self.eval()  # these members are only ever used for inference here

    def embed(self, batch_g1, batch_g2) -> list[dict]:
        """Per-member GNN + GSML forward pass - returns a list of
        {h_1, h_2, k_12} dicts, one per member."""
        out = []
        for model in self.models:
            h_1 = model.gnn(batch_g1.x, batch_g1.edge_index, batch_g1.edge_attr, batch_g1.batch)
            h_2 = model.gnn(batch_g2.x, batch_g2.edge_index, batch_g2.edge_attr, batch_g2.batch)
            k_12 = model.gsml(h_1, h_2)
            out.append({"h_1": h_1, "h_2": h_2, "k_12": k_12})
        return out

    def forward_at_given_v_r(self, T_r: torch.Tensor, v_r: torch.Tensor, z: torch.Tensor,
                              batch_g1, batch_g2, T_c_mix: torch.Tensor, v_c_mix: torch.Tensor) -> dict:
        """SYNTHETIC-style evaluation: v_r is externally given (already
        known, as in the synthetic dataset / benchmark_throughput.py /
        benchmark_convergence.py) - evaluate all K members AT THE SAME
        v_r and aggregate. Appropriate here because v_r is a genuine
        shared input, not something each member needs to solve for."""
        embeds = self.embed(batch_g1, batch_g2)
        a_res_l, Z_l, P_l, ln_phi_l, dPdv_l = [], [], [], [], []
        for model, e in zip(self.models, embeds):
            out = model.eos.forward_properties(T_r, v_r, z, e["h_1"], e["h_2"], e["k_12"], T_c_mix, v_c_mix)
            a_res_l.append(out["a_res"]); Z_l.append(out["Z"]); P_l.append(out["P"])
            ln_phi_l.append(out["ln_phi"]); dPdv_l.append(out["dP_dv_r"])
        return self._aggregate(a_res_l, Z_l, P_l, ln_phi_l, dPdv_l)

    def forward_at_experimental_point(self, T_r: torch.Tensor, P_exp: torch.Tensor, z: torch.Tensor,
                                       batch_g1, batch_g2, T_c_mix: torch.Tensor, v_c_mix: torch.Tensor,
                                       n_steps: int = 10) -> dict:
        """EXPERIMENTAL-style evaluation: v_r is NOT known - each member
        must solve for its OWN corrected volume via ITS OWN proxy +
        Newton correction (solve_volume_nstep), since different members'
        potential surfaces imply different correct volumes for the same
        target pressure. Used by benchmark_pareto.py.

        n_steps=10 (2026-07-18, see decisions.log) replaces the original
        single Newton step as the production default after a direct
        investigation found repeated correction, with a monotone-
        decrease safeguard against the small subset of points where
        iteration converges to a spurious root (solve_volume_nstep's
        docstring), reduces the median absolute pressure error from
        193.74% to approximately 0% across the real experimental set.
        n_steps=1 reproduces the original evaluation exactly."""
        embeds = self.embed(batch_g1, batch_g2)
        log_P = torch.log(P_exp.clamp(min=1.0))
        a_res_l, Z_l, P_l, ln_phi_l, dPdv_l, v_r_l = [], [], [], [], [], []
        for model, proxy, e in zip(self.models, self.proxies, embeds):
            v_r_0, _ = proxy(T_r, log_P, z, e["h_1"], e["h_2"])
            v_r_1 = solve_volume_nstep(model.eos, T_r, P_exp, z, e["h_1"], e["h_2"], e["k_12"],
                                        T_c_mix, v_c_mix, v_r_0, n_steps=n_steps)
            out = model.eos.forward_properties(T_r, v_r_1, z, e["h_1"], e["h_2"], e["k_12"], T_c_mix, v_c_mix)
            a_res_l.append(out["a_res"]); Z_l.append(out["Z"]); P_l.append(out["P"])
            ln_phi_l.append(out["ln_phi"]); dPdv_l.append(out["dP_dv_r"])
            v_r_l.append(v_r_1)
        agg = self._aggregate(a_res_l, Z_l, P_l, ln_phi_l, dPdv_l)
        v_r_stack = torch.stack(v_r_l, dim=0)
        agg["v_r_mean"] = v_r_stack.mean(dim=0)
        agg["v_r_std"] = v_r_stack.std(dim=0, unbiased=True)
        return agg

    @staticmethod
    def _aggregate(a_res_l, Z_l, P_l, ln_phi_l, dPdv_l) -> dict:
        a_res_stack = torch.stack(a_res_l, dim=0)
        Z_stack = torch.stack(Z_l, dim=0)
        P_stack = torch.stack(P_l, dim=0)
        ln_phi_stack = torch.stack(ln_phi_l, dim=0)
        dPdv_stack = torch.stack(dPdv_l, dim=0)
        return {
            "a_res_mean": a_res_stack.mean(dim=0), "a_res_std": a_res_stack.std(dim=0, unbiased=True),
            "Z_mean": Z_stack.mean(dim=0), "Z_std": Z_stack.std(dim=0, unbiased=True),
            "P_mean": P_stack.mean(dim=0), "P_std": P_stack.std(dim=0, unbiased=True),
            "ln_phi_mean": ln_phi_stack.mean(dim=0), "ln_phi_std": ln_phi_stack.std(dim=0, unbiased=True),
            "dP_dv_r_mean": dPdv_stack.mean(dim=0), "dP_dv_r_std": dPdv_stack.std(dim=0, unbiased=True),
        }
