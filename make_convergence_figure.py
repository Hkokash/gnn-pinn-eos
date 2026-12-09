"""
Milestone 5/6: Stage 1 / Stage 2 training convergence figure for the
manuscript (Section 4.1-4.2). Parses the real production training logs
directly (03-computation/results/stage1_production_v2fix.log and
stage2_production_v2fix.log) - no numbers are re-typed or estimated.

UPDATED (2026-07-18, see decisions.log): the original logs this figure
used to read (stage1_production.log, stage2_production.log, both dated
2026-07-09/10) predate a real dimensional-consistency bug fix in
l_stability and a change in how the per-epoch train_loss is aggregated
for logging (median of batches, not mean - see losses.py's and
train_stage1.py's docstrings for the full diagnosis, including a first
clamp-based fix attempt that was tried, found to disable the ideal-gas
term's gradient entirely, and reverted). train_loss is still plotted
exactly as recorded from the new logs, with no additional smoothing or
cropping applied here - the median-based aggregation is a change to how
the underlying number is computed during training, not a post-hoc
display transform.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

FONT_LABEL = 15
FONT_TICK = 13
FONT_LEGEND = 12.5

RESULTS_DIR = Path(__file__).resolve().parents[2] / "03-computation" / "results"
OUT_DIR = Path(__file__).resolve().parents[2] / "05-manuscript" / "figures"

COLOR_TRAIN = "#e34948"
COLOR_VAL = "#2a78d6"

STAGE1_RE = re.compile(
    r"epoch (\d+)/(\d+) train_loss=([\d.e+-]+) val_loss=([\d.e+-]+)")
STAGE2_RE = re.compile(
    r"epoch (\d+)/(\d+) train_loss=([\d.e+-]+) val_loss=([\d.e+-]+) "
    r"val_P_bubble=([\d.e+-]+) val_isofugacity=([\d.e+-]+)")


def parse_stage1(path: Path) -> tuple[list[int], list[float], list[float]]:
    epochs, train, val = [], [], []
    for line in path.read_text().splitlines():
        m = STAGE1_RE.search(line)
        if m:
            epochs.append(int(m.group(1)))
            train.append(float(m.group(3)))
            val.append(float(m.group(4)))
    return epochs, train, val


def parse_stage2(path: Path) -> tuple[list[int], list[float], list[float]]:
    epochs, train, val_iso = [], [], []
    for line in path.read_text().splitlines():
        m = STAGE2_RE.search(line)
        if m:
            epochs.append(int(m.group(1)))
            train.append(float(m.group(3)))
            val_iso.append(float(m.group(6)))
    return epochs, train, val_iso


def main() -> int:
    # Stage 1 unchanged by the 2026-07-27 held-out-split fix (Stage 1
    # never touches real experimental data) - still reads the same log.
    # Stage 2 was retrained under the corrected split (held_out_split.py),
    # so this reads the new log instead of the pre-fix v3fix one.
    s1_epochs, s1_train, s1_val = parse_stage1(RESULTS_DIR / "stage1_production_v3fix.log")
    s2_epochs, s2_train, s2_val = parse_stage2(RESULTS_DIR / "stage2_production_heldout.log")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=600)

    ax = axes[0]
    ax.plot(s1_epochs, s1_train, color=COLOR_TRAIN, linewidth=1.2, alpha=0.85, label="Train loss")
    ax.plot(s1_epochs, s1_val, color=COLOR_VAL, linewidth=2.0, label="Validation loss")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Epoch", fontsize=FONT_LABEL)
    ax.set_ylabel("Median batch loss, Stage 1 (log scale)", fontsize=FONT_LABEL)
    ax.tick_params(axis="both", labelsize=FONT_TICK)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=FONT_LEGEND, frameon=False)

    ax = axes[1]
    ax.plot(s2_epochs, s2_train, color=COLOR_TRAIN, linewidth=1.2, alpha=0.85, label="Train loss (total)")
    ax.plot(s2_epochs, s2_val, color=COLOR_VAL, linewidth=2.0, label="Validation isofugacity residual")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Epoch", fontsize=FONT_LABEL)
    ax.set_ylabel("Median batch loss, Stage 2 (log scale)", fontsize=FONT_LABEL)
    ax.tick_params(axis="both", labelsize=FONT_TICK)
    ax.grid(True, which="major", linestyle="-", linewidth=0.6, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=FONT_LEGEND, frameon=False)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "training_convergence.pdf"
    out_png = OUT_DIR / "training_convergence.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png)
    print(f"wrote {out_pdf} and {out_png}")
    print(f"Stage 1: {len(s1_epochs)} epochs parsed, final val_loss={s1_val[-1]:.4f}, "
          f"best val_loss={min(s1_val):.4f}")
    print(f"Stage 2: {len(s2_epochs)} epochs parsed, final val_isofugacity={s2_val[-1]:.4f}, "
          f"best val_isofugacity={min(s2_val):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
