"""Three independent from-scratch K=5 replicate ensembles (seed bases 201/301/401)
under the corrected held-out protocol, each followed by the thread-pinned genuine
flash evaluation. Production ensemble (models/ensemble/, seeds 101-105) untouched."""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
RESULTS = SRC.parents[1] / "03-computation" / "results"
MODELS = SRC.parents[1] / "03-computation" / "models"

for base in (201, 301, 401):
    out = f"ensemble_rep{base}"
    t0 = time.time()
    if (RESULTS / f"real_flash_heldout_rep{base}.csv").exists():  # resume support
        print(f"[rep] {out} already evaluated -> skipping", flush=True)
        continue
    print(f"[rep] training {out}", flush=True)
    subprocess.run([sys.executable, str(SRC / "train_ensemble.py"),
                    "--seed-base", str(base), "--output-dir", out], check=True, cwd=str(SRC))
    print(f"[rep] {out} trained in {time.time()-t0:.0f}s; evaluating", flush=True)
    subprocess.run([sys.executable, str(SRC / "run_real_flash_on_heldout.py"),
                    "--ensemble-dir", str(MODELS / out),
                    "--out-csv", str(RESULTS / f"real_flash_heldout_rep{base}.csv")],
                   check=True, cwd=str(SRC))
    print(f"[rep] {out} done at {time.time()-t0:.0f}s", flush=True)
