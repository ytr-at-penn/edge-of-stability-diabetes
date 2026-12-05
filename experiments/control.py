"""Below-edge control: repeat the full-batch and minibatch runs at eta*lambda* = 1.5, well below
the full-batch edge, for every batch size. At this step size the per-batch edge condition
eta * s_xx * lambda* < 2 is not crossed by most batches, so stalls should be attributable to
batch noise rather than to each batch being past its own edge.

Usage: python -m experiments.control
Writes results/raw/control_<batch>.npz and results/control.json.
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.eos import BatchMoments, load_data, outcome, sharpness, simulate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
RATIO = 1.5
STEPS = 100000
SEEDS = list(range(20))
BATCHES = [None, 32, 64, 128, 221]
WINDOW_FRACTION = 0.9


def stats(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else None, "n": len(values)}


def window_error(product, grid, r, steps):
    """Mean |prod w - r| / r over the final 10% of a run, per seed, in percent."""
    window = grid >= WINDOW_FRACTION * steps
    out = []
    for k in range(product.shape[0]):
        values = product[k, window]
        values = values[np.isfinite(values)]
        out.append(float(np.mean(np.abs(values - r) / r) * 100) if values.size else None)
    return out


def batch_moment_sample(x, y, batch):
    if batch is None:
        sxx = float(np.mean(x * x))
        return {"mean": sxx, "std": 0.0, "q01": sxx, "q50": sxx, "q99": sxx, "fraction_above_threshold": 0.0}
    moments = BatchMoments(x, y, batch, 0)
    sxx, _ = moments.take(50000)
    return {
        "mean": float(sxx.mean()), "std": float(sxx.std()),
        "q01": float(np.quantile(sxx, 0.01)), "q50": float(np.quantile(sxx, 0.5)), "q99": float(np.quantile(sxx, 0.99)),
        "fraction_above_threshold": float(np.mean(sxx > 2 / RATIO)),
    }


def name(batch):
    return "full" if batch is None else f"B{batch}"


def main():
    start = time.time()
    x, y = load_data()
    output = {
        "ratio": RATIO, "steps": STEPS, "seeds": SEEDS, "window_fraction": WINDOW_FRACTION,
        "batch_edge": "eta * s_xx * lambda* = 2, i.e. s_xx = 2/(eta lambda*) = 2/ratio for a batch at its own minimum on the balanced line",
        "threshold_sxx": 2 / RATIO,
        "settings": {},
    }
    for batch in BATCHES:
        runs = [dict(x=x, y=y, batch=batch, seed=s, ratio=RATIO) for s in SEEDS]
        out = simulate(runs, STEPS, track_stalls=True)
        info = out["info"][0]
        r, w_star = info["r"], info["w_star"]
        final = out["final"]
        products = final.prod(1)
        finite = np.isfinite(final).all(1)
        lam_end = np.full(len(SEEDS), np.nan)
        if finite.any():
            lam_end[finite] = sharpness(np.abs(final[finite]), info["s_xx"], r)
        run_rows = []
        for k, seed in enumerate(SEEDS):
            p = products[k]
            run_rows.append({
                "seed": seed, "outcome": outcome(p, out["diverged"][k], r),
                "final_product": None if not np.isfinite(p) else float(p),
                "final_relative_error_percent": None if not np.isfinite(p) else float(abs(p - r) / r * 100),
                "iterate_distance": None if not np.isfinite(out["iterate"][k, -1]) else float(out["iterate"][k, -1]),
                "projected_distance": None if not np.isfinite(out["projected"][k, -1]) else float(out["projected"][k, -1]),
                "sharpness_gap": None if not np.isfinite(lam_end[k]) else float(2 / info["eta"] - lam_end[k]),
                "stall": out["stalls"][k],
            })
        window = window_error(out["product"], out["grid"], r, STEPS)
        counts = {"diverged": 0, "stalled": 0, "near": 0, "elsewhere": 0}
        for row in run_rows:
            counts[row["outcome"]] += 1
        movable = [row for row in run_rows if row["outcome"] in ("near", "elsewhere")]
        moments = batch_moment_sample(x, y, batch)
        entry = {
            "batch": batch, "constants": info, "outcomes": counts,
            "window_relative_error_percent": stats(window),
            "final_relative_error_percent": stats([row["final_relative_error_percent"] for row in run_rows]),
            "iterate_distance_not_stalled": stats([row["iterate_distance"] for row in movable]),
            "projected_distance_not_stalled": stats([row["projected_distance"] for row in movable]),
            "sharpness_gap_not_stalled": stats([row["sharpness_gap"] for row in movable]),
            "stalled_seeds": [row["seed"] for row in run_rows if row["outcome"] == "stalled"],
            "diverged_seeds": [row["seed"] for row in run_rows if row["outcome"] == "diverged"],
            "stalls": [row["stall"] for row in run_rows if row["stall"]],
            "batch_moment": moments, "runs": run_rows,
        }
        output["settings"][name(batch)] = entry
        RAW.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            RAW / f"control_{name(batch)}.npz", grid=out["grid"], product=out["product"],
            projected=out["projected"], iterate=out["iterate"], final=final,
            previous=out["previous"], diverged=out["diverged"],
        )
        print(f"control {name(batch)}: {counts} window {entry['window_relative_error_percent']}", flush=True)
    output["meta"] = {
        "script": "experiments/control.py", "command": "python -m experiments.control",
        "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
        "wall_seconds": time.time() - start,
    }
    (ROOT / "results" / "control.json").write_text(json.dumps(output, indent=1), encoding="utf-8")
    print(f"wrote results/control.json in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
