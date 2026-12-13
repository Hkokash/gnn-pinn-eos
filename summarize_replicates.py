"""
FPE round 2 (Reviewer 1: 3+ replicate seeds). Summarizes the production K=5
ensemble (seeds 101-105) and the from-scratch replicate ensembles (seed bases
201/301/401) under the identical genuine bubble-point flash on the 201-point
held-out test split: median relative pressure error, fraction within 5%,
pure/binary medians, per-compound warm medians. Writes a LaTeX table and a CSV.
Usage: python summarize_replicates.py [--allow-missing]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "03-computation" / "results"
TAB = ROOT / "05-manuscript" / "tables"
RUNS = [("Production (101--105)", RES / "real_flash_heldout.csv")] + [
    (f"Replicate ({b}--{b+4})", RES / f"real_flash_heldout_rep{b}.csv") for b in (201, 301, 401)]


def stats(d: pd.DataFrame) -> dict:
    out = {}
    for cond in ("warm", "cold"):
        s = d[d.condition == cond]
        assert len(s) == 201, (cond, len(s))
        out[f"{cond}_median"] = 100 * s.P_rel_err.median()
        out[f"{cond}_w5"] = 100 * (s.P_rel_err <= 0.05).mean()
    w = d[d.condition == "warm"]
    out["warm_pure"] = 100 * w[w.is_pure].P_rel_err.median()
    out["warm_binary"] = 100 * w[~w.is_pure].P_rel_err.median()
    for fl, g in w.groupby("fluid"):
        out[f"fluid_{fl}"] = 100 * g.P_rel_err.median()
    return out


def main() -> int:
    rows = []
    for name, p in RUNS:
        if not p.exists():
            if "--allow-missing" in sys.argv:
                print("missing", p.name); continue
            raise FileNotFoundError(p)
        r = stats(pd.read_csv(p)); r["run"] = name; rows.append(r)
    df = pd.DataFrame(rows).set_index("run")
    df.to_csv(RES / "replicate_summary.csv")
    print(df.round(1).T.to_string())
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Run-to-run variability: the production ensemble and three ensembles retrained from "
             r"scratch with different seeds, all evaluated with the identical bubble-point flash on the "
             r"201-point test split. Errors are relative bubble-pressure errors.}",
             r"\label{tab:replicates}", r"\small",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Warm start} & \multicolumn{2}{c}{Cold start}\\",
             r"Ensemble (seeds) & Median [\%] & Within 5\% [\%] & Median [\%] & Within 5\% [\%]\\", r"\midrule"]
    for run, r in df.iterrows():
        lines.append(f"{run} & {r.warm_median:.1f} & {r.warm_w5:.1f} & {r.cold_median:.1f} & {r.cold_w5:.1f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (TAB / "replicates.tex").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", TAB / "replicates.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
