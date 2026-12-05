"""Test the stall mechanism: for every run that ends stalled, record the batch second moment s_xx
used in the step at which its product last falls below 1e-3 (earlier dips that recover are ignored). A batch is past its own edge when eta * s_xx * lambda* > 2,
i.e. s_xx > 2/(eta lambda*) = 2/ratio for a batch at its own minimum on the balanced line.

Usage: python -m experiments.stall_check
Writes results/stalls.json.
"""
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"  # one BLAS thread: the Windows commit limit is tight here

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.eos import BatchMoments, load_data, outcome, simulate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RATIOS = {"subcritical": 1.975, "critical": 2.000, "supercritical": 2.025, "below_edge": 1.5}
BATCHES = [32, 64, 128]
STEPS = 100000
SEEDS = list(range(20))


def stats(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "min": float(np.min(values)), "max": float(np.max(values)), "n": len(values)}


def main():
    start = time.time()
    x, y = load_data()
    output = {
        "definition": "for each run that ends stalled (finite |prod w| < 1e-3 at the final step), the last step at which "
                      "|prod w| falls from at least 1e-3 to below 1e-3 (n_first_stalls counts these runs); "
                      "sxx_before is the batch second moment used in that step; "
                      "a batch is past its edge when sxx_before > 2/(eta lambda*) = 2/ratio",
        "steps": STEPS, "settings": {},
    }
    for batch in BATCHES:
        for regime, ratio in RATIOS.items():
            runs = [dict(x=x, y=y, batch=batch, seed=s, ratio=ratio) for s in SEEDS]
            out = simulate(runs, STEPS, track_stalls=True)
            info = out["info"][0]
            r = info["r"]
            counts = {"diverged": 0, "stalled": 0, "near": 0, "elsewhere": 0}
            for k in range(len(SEEDS)):
                counts[outcome(out["final"][k].prod(), out["diverged"][k], r)] += 1
            threshold = 2 / ratio
            records = []
            for k, stall in enumerate(out["stalls"]):
                if stall is None:
                    continue
                records.append({"seed": SEEDS[k], **stall, "threshold_sxx": threshold,
                                "past_edge": bool(stall["sxx_before"] > threshold)})
            sxx = [i["sxx_before"] for i in records]
            # Sample the stationary batch-moment distribution for context.
            moments = BatchMoments(x, y, batch, 0)
            draws, _ = moments.take(20000)
            output["settings"][f"B{batch}_{regime}"] = {
                "batch": batch, "ratio": ratio, "eta": info["eta"], "r": r, "outcomes": counts,
                "n_first_stalls": len(records), "records": records,
                "sxx_before_stall": stats(sxx),
                "fraction_past_edge_at_stall": (float(np.mean([i["past_edge"] for i in records])) if records else None),
                "batch_moment": {
                    "mean": float(draws.mean()), "std": float(draws.std()),
                    "q01": float(np.quantile(draws, 0.01)), "q50": float(np.quantile(draws, 0.5)),
                    "q99": float(np.quantile(draws, 0.99)), "threshold": threshold,
                    "fraction_above_threshold": float(np.mean(draws > threshold)),
                },
            }
            print(f"B{batch} {regime} ({ratio}): outcomes {counts}, terminal stalls {len(records)}, "
                  f"past edge at stall {output['settings'][f'B{batch}_{regime}']['fraction_past_edge_at_stall']}", flush=True)
            del out, moments, draws
            gc.collect()
    output["meta"] = {
        "script": "experiments/stall_check.py", "command": "python -m experiments.stall_check",
        "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
        "wall_seconds": time.time() - start,
    }
    (ROOT / "results" / "stalls.json").write_text(json.dumps(output, indent=1), encoding="utf-8")
    print(f"wrote results/stalls.json in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
