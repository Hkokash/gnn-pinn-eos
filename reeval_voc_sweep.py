"""Re-evaluates the already-trained VOC sweep checkpoints (from
experiment_voc_sweep.py) with the FIXED evaluate_single_model (n_steps=10
for accuracy/isofugacity, matching this project's established production
evaluation protocol - see experiment_voc_sweep.py's updated docstring for
why the original 1-step-only version gave nonsense accuracy numbers).
No retraining - reuses the checkpoint files already on disk."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_voc_sweep import MODELS_DIR, OUT_DIR, evaluate_single_model  # noqa: E402


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoints = {
        "baseline_production": MODELS_DIR / "stage2_finetune_best.pt",
        "stage2_reretrain_no_voc": OUT_DIR / "stage2_reretrain_no_voc.pt",
        "voc_delta0.1": OUT_DIR / "voc_delta0.1.pt",
        "voc_delta0.5": OUT_DIR / "voc_delta0.5.pt",
        "voc_delta1.5": OUT_DIR / "voc_delta1.5.pt",
        "voc_delta0.1_plus_vaporfix": OUT_DIR / "voc_delta0.1_plus_vaporfix.pt",
    }
    results = {}
    for label, ckpt_path in checkpoints.items():
        print(f"[reeval] evaluating {label} ({ckpt_path}) with n_steps=10 ...", file=sys.stderr)
        results[label] = evaluate_single_model(ckpt_path, device)
        print(f"[reeval] {label}: {results[label]}", file=sys.stderr)
        with open(OUT_DIR / "sweep_results_corrected.json", "w") as f:
            json.dump(results, f, indent=2)
    print(f"[reeval] DONE - wrote {OUT_DIR / 'sweep_results_corrected.json'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
