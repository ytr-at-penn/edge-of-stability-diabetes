"""Full sweep. Usage: python -m experiments.run_all
Writes results/raw/<task>.npz (trajectory records) and results/sweep.json (per-run summaries).
Analysis is in experiments/analyse.py."""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"  # one BLAS thread per worker: avoids exhausting the Windows commit limit

import json
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.eos import REGIMES, load_data, outcome, sharpness, simulate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
SEEDS = list(range(20))
BATCHES = [32, 64, 128, 221]
DROPS = [0, 5, 10, 20]
WORKERS = 4
STEPS = {"subcritical": 100000, "supercritical": 100000, "critical": 2000000}


def tasks():
    found = []
    for regime in REGIMES:
        found.append({"drop": 0, "batch": None, "regime": regime})
    for drop in DROPS:
        for batch in BATCHES:
            for regime in REGIMES:
                found.append({"drop": drop, "batch": batch, "regime": regime})
    return found


def name(task):
    return f"drop{task['drop']}_{'full' if task['batch'] is None else 'B' + str(task['batch'])}_{task['regime']}"


def run_task(task):
    start, cpu = time.time(), time.process_time()
    x, y = load_data(task["drop"])
    steps = STEPS[task["regime"]]
    runs = [dict(x=x, y=y, batch=task["batch"], seed=s, ratio=REGIMES[task["regime"]]) for s in SEEDS]
    out = simulate(runs, steps)
    info = out["info"][0]
    r = info["r"]
    final = out["final"]
    finite = np.isfinite(final).all(1)
    lam_end = np.full(len(SEEDS), np.nan)
    if finite.any():
        lam_end[finite] = sharpness(np.abs(final[finite]), info["s_xx"], r)
    summaries = []
    for k, seed in enumerate(SEEDS):
        p = out["product"][k, -1]
        summaries.append({
            "seed": seed,
            "outcome": outcome(p, out["diverged"][k], r),
            "final_product": None if not np.isfinite(p) else float(p),
            "negatives": int((final[k] < 0).sum()) if finite[k] else None,
            "projected_distance": None if not np.isfinite(out["projected"][k, -1]) else float(out["projected"][k, -1]),
            "iterate_distance": None if not np.isfinite(out["iterate"][k, -1]) else float(out["iterate"][k, -1]),
            "sharpness_final": None if not np.isfinite(lam_end[k]) else float(lam_end[k]),
            "sharpness_gap": None if not np.isfinite(lam_end[k]) else float(2 / info["eta"] - lam_end[k]),
        })
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RAW / f"{name(task)}.npz", grid=out["grid"], projected=out["projected"], iterate=out["iterate"],
                        product=out["product"], final=final, previous=out["previous"], diverged=out["diverged"])
    summary = {**task, "name": name(task), "steps": steps, "n_samples": len(x), "constants": info, "runs": summaries,
               "wall_seconds": time.time() - start, "cpu_seconds": time.process_time() - cpu}
    (RAW / f"{name(task)}.json").write_text(json.dumps(summary), encoding="utf-8")
    return summary


def main():
    work = tasks()
    # longest first so the pool stays busy
    work.sort(key=lambda t: (STEPS[t["regime"]] * (t["batch"] or 1)), reverse=True)
    start = time.time()
    results = []
    pending = []
    for i in work:
        done = RAW / f"{name(i)}.json"
        if done.exists() and (RAW / f"{name(i)}.npz").exists():
            results.append(json.loads(done.read_text(encoding="utf-8")))
        else:
            pending.append(i)
    print(f"{len(results)} tasks already done, {len(pending)} to run", flush=True)
    with Pool(WORKERS, maxtasksperchild=1) as pool:
        for i in pool.imap_unordered(run_task, pending):
            results.append(i)
            print(f"done {i['name']} in {i['wall_seconds']:.0f}s", flush=True)
    results.sort(key=lambda t: (t["drop"], t["batch"] or 0, t["regime"]))
    import sklearn
    import scipy
    meta = {
        "script": "experiments/run_all.py (simulation in experiments/eos.py)",
        "command": "python -m experiments.run_all",
        "wall_seconds_total": time.time() - start,
        "cpu_seconds_total": sum(i["cpu_seconds"] for i in results),
        "processes": WORKERS,
        "python": sys.version.split()[0], "numpy": np.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "sweep.json").write_text(json.dumps({"meta": meta, "tasks": results}, indent=1), encoding="utf-8")
    print(f"total {meta['wall_seconds_total']:.0f}s wall, {meta['cpu_seconds_total']:.0f}s cpu")


if __name__ == "__main__":
    main()
