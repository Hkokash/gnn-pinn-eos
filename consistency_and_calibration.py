"""(1) Maxwell/Gibbs-Duhem consistency: per member vs. ensemble mean.
Identity (exact for any single potential): sum_i z_i ln(phi_i) = a_res + (Z - 1) - ln Z.
Evaluated on the 201 held-out (T, x, P_exp) liquid-branch states, each member at its
own Newton-converged volume. Because ln Z is nonlinear, averaging members breaks the
identity by exactly ln(mean Z) - mean(ln Z) (Jensen gap); reported here.
(2) Calibration coverage of the genuine-flash ensemble std (warm start): fraction of
points with |P_mean - P_exp| <= k * std, k = 1, 2."""
import numpy as np
import pandas as pd
import torch
from pathlib import Path

torch.set_num_threads(1)
from torch.utils.data import DataLoader  # noqa: E402
from ensemble_evaluator import EnsembleNeuralEoS  # noqa: E402
from experimental_dataset import ExperimentalVLEDataset, collate_experimental  # noqa: E402
from flash_proxy import solve_volume_nstep  # noqa: E402
from held_out_split import restrict_dataset_to_test  # noqa: E402

RES = Path(__file__).resolve().parents[2] / "03-computation" / "results"


def gd(lnphi, z, a, Z):
    return ((z * lnphi).sum(1, keepdim=True) - (a + Z - 1 - torch.log(Z.clamp(min=1e-6)))).abs()


ds = restrict_dataset_to_test(ExperimentalVLEDataset())
ens = EnsembleNeuralEoS()
member_res, mean_res, jensen = [], [], []
for b in DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_experimental):
    emb = ens.embed(b["batch_g1"], b["batch_g2"])
    logP = torch.log(b["P_exp"].clamp(min=1.0))
    outs = []
    for m, px, e in zip(ens.models, ens.proxies, emb):
        v0, _ = px(b["T_r_L"], logP, b["x"], e["h_1"], e["h_2"])
        v = solve_volume_nstep(m.eos, b["T_r_L"], b["P_exp"], b["x"], e["h_1"], e["h_2"], e["k_12"],
                               b["T_c_mix_x"], b["v_c_mix_x"], v0, n_steps=10)
        o = m.eos.forward_properties(b["T_r_L"], v, b["x"], e["h_1"], e["h_2"], e["k_12"],
                                     b["T_c_mix_x"], b["v_c_mix_x"])
        outs.append({k: o[k].detach() for k in ("a_res", "Z", "ln_phi")})
        member_res.append(gd(outs[-1]["ln_phi"], b["x"], outs[-1]["a_res"], outs[-1]["Z"]))
    st = {k: torch.stack([o[k] for o in outs]) for k in ("a_res", "Z", "ln_phi")}
    Zs = st["Z"].clamp(min=1e-6)
    mean_res.append(gd(st["ln_phi"].mean(0), b["x"], st["a_res"].mean(0), Zs.mean(0)))
    jensen.append((torch.log(Zs.mean(0)) - torch.log(Zs).mean(0)).abs())

q = lambda t: np.percentile(torch.cat(t).numpy().ravel(), [50, 95, 100])
print("Gibbs-Duhem residual |sum z lnphi - (a + Z - 1 - lnZ)|, liquid branch, 201 held-out states:")
print("  per member      median/95th/max: %.2e %.2e %.2e" % tuple(q(member_res)))
print("  ensemble mean   median/95th/max: %.2e %.2e %.2e" % tuple(q(mean_res)))
print("  Jensen gap ln(mean Z) - mean(ln Z) median/95th/max: %.2e %.2e %.2e" % tuple(q(jensen)))

df = pd.read_csv(RES / "real_flash_heldout.csv")
w = df[df.condition == "warm"]
err = (w.P_flash_pred - w.P_exp).abs()
for k in (1, 2):
    print(f"calibration: fraction with |P_mean - P_exp| <= {k} std: {100*(err <= k*w.P_flash_std).mean():.1f}% "
          f"(nominal Gaussian {68.3 if k == 1 else 95.4}%)")
