"""Turn results/sweep.json + results/raw/*.npz into results/results.json.
Usage: python -m experiments.analyse"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.eos import REGIMES, exact_orbit, load_data, supercritical_prediction  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SCRIPT = "experiments/analyse.py"
THRESHOLD = 1.5


def raw(name):
    return np.load(RESULTS / "raw" / f"{name}.npz")


def stats(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else None, "n": len(values)}


def window_relative_error(data, r, fraction=0.9):
    """Mean |prod w - r| / r over the final fraction of each run, in percent, per seed."""
    grid = data["grid"].astype(float)
    window = grid >= fraction * grid[-1]
    values = []
    for k in range(data["product"].shape[0]):
        sample = data["product"][k, window]
        sample = sample[np.isfinite(sample)]
        values.append(float(np.mean(np.abs(sample - r) / r) * 100) if sample.size else None)
    return values


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n, in percent."""
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return {"low_percent": float(max(0.0, centre - half) * 100), "high_percent": float(min(1.0, centre + half) * 100)}


def outcome_intervals(counts, n=20):
    return {key: wilson(value, n) for key, value in counts.items()}


def slope(x, y):
    ok = np.isfinite(x) & np.isfinite(y) & (y > 0)
    if ok.sum() < 3:
        return None
    return float(np.polyfit(x[ok], np.log(y[ok]), 1)[0])


def critical_exponents(data, low, high, rows):
    grid = data["grid"].astype(float)
    window = (grid >= low) & (grid <= high)
    return [slope(np.log(grid[window]), data["projected"][k, window]) for k in rows]


def rate_fit(grid, values, low, high):
    """Per-step rate exp(slope) of log(values) against t on even steps with low <= value <= high."""
    ok = (grid % 2 == 0) & np.isfinite(values) & (values >= low) & (values <= high)
    s = slope(grid[ok].astype(float), values[ok])
    return (None, int(ok.sum())) if s is None else (float(np.exp(s)), int(ok.sum()))


def decay_error(fitted, predicted):
    """Relative error (%) of the per-step decay constant -log(rate)."""
    if fitted is None:
        return None
    return float(abs(np.log(fitted) - np.log(predicted)) / abs(np.log(predicted)) * 100)


def main():
    sweep = json.loads((RESULTS / "sweep.json").read_text(encoding="utf-8"))
    tasks = {i["name"]: i for i in sweep["tasks"]}
    x, y = load_data()
    r = float(np.mean(x * y))
    lam = 5 * r ** 1.6
    out = {
        "provenance": {
            "simulation": "experiments/eos.py, run by experiments/run_all.py (command: python -m experiments.run_all)",
            "analysis": f"{SCRIPT} (command: python -m experiments.analyse)",
            "figures": "experiments/figures.py (command: python -m experiments.figures)",
            "raw_data": "results/raw/<task>.npz; per-run summaries in results/sweep.json",
            "note": "Re-implementation, separate from the original script, run.py in the original project repository, which produced the preliminary results. No number here comes from the original script or its preliminary results.",
        },
        "data": {
            "source": "sklearn.datasets.load_diabetes(scaled=False) (Efron, Hastie, Johnstone and Tibshirani 2004)",
            "N": len(x), "feature": "bmi", "standardisation": "once on all rows, zero mean and unit variance (ddof=0)",
            "r": r, "lambda_star": lam, "w_star": r ** 0.2,
            "eta": {k: v / lam for k, v in REGIMES.items()}, "two_over_eta": {k: 2 * lam / v for k, v in REGIMES.items()},
            "script": SCRIPT,
        },
        "setup": {
            "model": "depth-5 width-1 linear network, no bias, float64",
            "loss": "(1/2B) sum (w5...w1 x - y)^2",
            "seeds": "init default_rng(s), batch order default_rng(1000+s), s = 0..19",
            "init": "w_i = w* exp(0.2 z_i), z ~ N(0, I_5), w* = r^(1/5)",
            "steps": {"subcritical": 100000, "supercritical": 100000, "critical": 2000000},
            "critical_fit_window": [200000, 2000000], "earlier_critical_fit_window": [20000, 200000],
            "batch_sizes": [32, 64, 128, 221],
            "batching": "fresh permutation each epoch (Generator.permuted), floor(N/B) batches, last partial batch dropped",
            "outcomes": "diverged: non-finite or |prod w| > 1e3 (checked at every recorded step); stalled: |prod w| < 1e-3 at the end; near: |prod w - r|/r < 1.5% at the end; elsewhere: the rest",
            "distances": "projected: ||u - r^(1/5) 1|| with u the Euclidean projection of |w| onto {prod u = r} (KKT bisection); iterate: || |w| - r^(1/5) 1 ||; both only when the number of negative weights is even",
            "spread": "± is the sample standard deviation (ddof=1) over the seeds counted",
            "sharpness_gap": "2/eta - top eigenvalue of the full-data Hessian at the final iterate",
            "window_metric": "mean |prod w - r|/r over recorded steps in the final 10% of each run, per seed; ± is the sample standard deviation across seeds",
            "batch_edge": "a batch at its own minimum on the balanced line is past its edge when eta*s_xx*lambda* > 2, i.e. s_xx > 2/(eta lambda*) = 2/ratio",
            "threshold_percent": THRESHOLD,
        },
        "fullbatch": {}, "minibatch": {}, "outliers": {}, "todo": [],
    }

    # ---- full batch, critical
    name = "drop0_full_critical"
    data, task = raw(name), tasks[name]
    rows = list(range(20))
    main_fit = critical_exponents(data, 2e5, 2e6, rows)
    early_fit = critical_exponents(data, 2e4, 2e5, rows)
    s_main, s_early = stats(main_fit), stats(early_fit)
    out["fullbatch"]["critical"] = {
        "outcomes": count(task), "exponent_per_seed": main_fit, "exponent": s_main,
        "error_percent": abs(s_main["mean"] + 0.5) / 0.5 * 100,
        "within_threshold": sum(abs(e + 0.5) / 0.5 * 100 < THRESHOLD for e in main_fit),
        "earlier_window_exponent": s_early, "earlier_window_error_percent": abs(s_early["mean"] + 0.5) / 0.5 * 100,
        "final_projected_distance": stats([i["projected_distance"] for i in task["runs"]]),
        "definition": "OLS slope of log projected distance against log t on recorded steps in the window, per seed; error = |mean + 0.5| / 0.5",
        "window_relative_error_percent": stats(window_relative_error(data, r)),
        "outcome_intervals": outcome_intervals(count(task)),
        "source": f"results/raw/{name}.npz", "script": SCRIPT,
    }

    # ---- full batch, subcritical
    name = "drop0_full_subcritical"
    data, task = raw(name), tasks[name]
    eta = REGIMES["subcritical"] / lam
    per_seed = []
    for k, run in enumerate(task["runs"]):
        fitted, points = rate_fit(data["grid"], np.abs(data["product"][k] - r), 1e-11, 1e-5)
        predicted = eta * run["sharpness_final"] - 1
        per_seed.append({"seed": run["seed"], "rate": fitted, "predicted_rate": predicted, "points": points,
                         "error_percent": decay_error(fitted, predicted), "limit_sharpness": run["sharpness_final"],
                         "projected_distance": run["projected_distance"]})
    errors = [i["error_percent"] for i in per_seed]
    failed = [i["seed"] for i in per_seed if i["error_percent"] is None or i["error_percent"] >= THRESHOLD]
    kept = [i["error_percent"] for i in per_seed if i["seed"] not in failed]
    out["fullbatch"]["subcritical"] = {
        "outcomes": count(task), "per_seed": per_seed,
        "rate": stats([i["rate"] for i in per_seed]), "predicted_rate": stats([i["predicted_rate"] for i in per_seed]),
        "error_percent": stats(errors), "within_threshold": 20 - len(failed), "failed_seeds": failed,
        "error_percent_without_failed": stats(kept),
        "limit_sharpness": stats([i["limit_sharpness"] for i in per_seed]),
        "relative_sharpness_gap_percent": stats([(2 / eta - i["limit_sharpness"]) / (2 / eta) * 100 for i in per_seed]),
        "limit_above_lambda_star": sum(i["limit_sharpness"] > lam for i in per_seed),
        "limit_below_two_over_eta": sum(i["limit_sharpness"] < 2 / eta for i in per_seed),
        "final_projected_distance": stats([i["projected_distance"] for i in per_seed]),
        "definition": "rate = exp(slope) of log|prod w - r| against t on even steps with 1e-11 <= |prod w - r| <= 1e-5; predicted rate beta = eta*lambda(final) - 1 (Theorem 5.1, beta = 1 - (2 - eta*lambda)); error = relative error of -log(rate)",
        "window_relative_error_percent": stats(window_relative_error(data, r)),
        "outcome_intervals": outcome_intervals(count(task)),
        "source": f"results/raw/{name}.npz", "script": SCRIPT,
    }

    # ---- full batch, supercritical
    name = "drop0_full_supercritical"
    data, task = raw(name), tasks[name]
    prediction = supercritical_prediction(r, REGIMES["supercritical"])
    exact = exact_orbit(r, REGIMES["supercritical"])
    amplitudes = list(0.5 * np.linalg.norm(np.abs(data["final"]) - np.abs(data["previous"]), axis=1))
    rates = [rate_fit(data["grid"], data["projected"][k], 1e-10, 1e-4) for k in range(20)]
    a = stats(amplitudes)
    rate = stats([i[0] for i in rates])
    out["fullbatch"]["supercritical"] = {
        "outcomes": count(task),
        "amplitude_per_seed": amplitudes, "amplitude": a,
        "predicted_amplitude": prediction["amplitude"], "exact_orbit_amplitude": exact["amplitude"],
        "amplitude_error_percent": abs(a["mean"] - prediction["amplitude"]) / prediction["amplitude"] * 100,
        "amplitude_error_vs_exact_percent": abs(a["mean"] - exact["amplitude"]) / exact["amplitude"] * 100,
        "rate_per_seed": [i[0] for i in rates], "rate": rate,
        "predicted_rate": prediction["rate"], "exact_linearised_rate": exact["rate"],
        "rate_error_percent": decay_error(rate["mean"], prediction["rate"]),
        "rate_error_vs_exact_percent": decay_error(rate["mean"], exact["rate"]),
        "theory_constants": prediction, "exact_orbit": exact,
        "definition": "amplitude = 0.5 || |w_T| - |w_(T-1)| ||; predicted amplitude sqrt(eps/c), c = (eta/2 D3)^2 - (eta/6) D4 on the balanced line; rate = exp(slope) of log projected distance against t on even steps with 1e-10 <= d <= 1e-4; predicted rate 1 - eta nu eps/(2c), nu = 4 r^(2-4/5); exact: period-2 orbit of GD on the balanced line and the square root of the largest |eigenvalue| of the two-step Jacobian there; rate errors are relative errors of -log(rate)",
        "window_relative_error_percent": stats(window_relative_error(data, r)),
        "outcome_intervals": outcome_intervals(count(task)),
        "source": f"results/raw/{name}.npz", "script": SCRIPT,
    }

    sharp = [i["sharpness_final"] for i in tasks[name]["runs"]]
    values = sorted({round(v, 4) for v in sharp})
    out["fullbatch"]["supercritical"]["final_sharpness_values"] = {str(v): sum(round(s, 4) == v for s in sharp) for v in values}
    out["fullbatch"]["supercritical"]["orbit_relative_deviation_percent"] = [abs(exact["a1"] ** 5 - r) / r * 100, abs(exact["a2"] ** 5 - r) / r * 100]

    # ---- sharpness gap, full batch
    for regime in REGIMES:
        task = tasks[f"drop0_full_{regime}"]
        out["fullbatch"][regime]["sharpness_gap"] = stats([i["sharpness_gap"] for i in task["runs"] if i["outcome"] in ("near", "elsewhere")])
        out["fullbatch"][regime]["iterate_distance"] = stats([i["iterate_distance"] for i in task["runs"]])

    # ---- minibatch
    for batch in (32, 64, 128, 221):
        for regime, ratio in REGIMES.items():
            name = f"drop0_B{batch}_{regime}"
            task, data = tasks[name], raw(name)
            near = [i for i in task["runs"] if i["outcome"] == "near"]
            moving = [i for i in task["runs"] if i["outcome"] in ("near", "elsewhere")]
            entry = {
                "outcomes": count(task),
                "outcome_intervals": outcome_intervals(count(task)),
                "window_relative_error_percent": stats(window_relative_error(data, r)),
                "projected_distance_near": stats([i["projected_distance"] for i in near]),
                "iterate_distance_near": stats([i["iterate_distance"] for i in near]),
                "projected_distance_not_stalled": stats([i["projected_distance"] for i in moving]),
                "iterate_distance_not_stalled": stats([i["iterate_distance"] for i in moving]),
                "sharpness_gap_not_stalled": stats([i["sharpness_gap"] for i in moving]),
                "stalled_seeds": [i["seed"] for i in task["runs"] if i["outcome"] == "stalled"],
                "diverged_seeds": [i["seed"] for i in task["runs"] if i["outcome"] == "diverged"],
                "steps": task["steps"], "source": f"results/raw/{name}.npz and results/sweep.json", "script": SCRIPT,
            }
            elsewhere = [i for i in task["runs"] if i["outcome"] == "elsewhere"]
            entry["relative_deviation_elsewhere_percent"] = stats([abs(i["final_product"] - r) / r * 100 for i in elsewhere])
            entry["relative_deviation_elsewhere_range_percent"] = (
                [min(abs(i["final_product"] - r) / r * 100 for i in elsewhere), max(abs(i["final_product"] - r) / r * 100 for i in elsewhere)] if elsewhere else None)
            entry["odd_negative_not_stalled"] = sum(1 for i in moving if i["negatives"] is not None and i["negatives"] % 2 == 1)
            entry["batches_per_epoch"] = len(x) // batch
            entry["epochs"] = task["steps"] / (len(x) // batch)
            if regime == "critical":
                rows = [k for k, i in enumerate(task["runs"]) if i["outcome"] in ("near", "elsewhere")]
                grid = data["grid"]
                window = (grid >= 2e5) & (grid <= 2e6)
                usable = [k for k in rows if np.nanmin(data["projected"][k, window]) > 1e-12]
                entry["exponent_not_stalled"] = stats(critical_exponents(data, 2e5, 2e6, usable))
                entry["exponent_runs_at_machine_precision"] = len(rows) - len(usable)
            out["minibatch"].setdefault(str(batch), {})[f"{ratio:.3f}"] = entry

    # ---- outlier check
    for drop in (5, 10, 20):
        block = {}
        changed = []
        for batch in (32, 64, 128, 221):
            for regime, ratio in REGIMES.items():
                task = tasks[f"drop{drop}_B{batch}_{regime}"]
                base = out["minibatch"][str(batch)][f"{ratio:.3f}"]["outcomes"]
                now = count(task)
                block.setdefault(str(batch), {})[f"{ratio:.3f}"] = {"outcomes": now, "N": task["n_samples"], "r": task["constants"]["r"]}
                if now != base:
                    changed.append({"batch": batch, "ratio": ratio, "all_rows": base, f"drop{drop}": now})
        out["outliers"][f"drop{drop}"] = {"settings": block, "changed": changed, "n_changed": len(changed),
                                          "definition": f"remove the {drop} BMI values with largest |z| (z on all 442 rows), re-standardise on the rest (ddof=0), recompute r, lambda*, eta, repeat all minibatch runs",
                                          "script": SCRIPT}

    # ---- below-edge control and stall check (separate scripts, included when present)
    for key in ("control", "stalls"):
        path = RESULTS / f"{key}.json"
        if path.exists():
            out[key] = json.loads(path.read_text(encoding="utf-8"))

    meta = sweep["meta"]
    out["compute"] = {**meta, "hardware": hardware(), "script": "experiments/run_all.py"}
    out["figures"] = {
        "distance_subcritical": "inputs/figures/distance_subcritical.pdf",
        "distance_critical": "inputs/figures/distance_critical.pdf",
        "distance_supercritical": "inputs/figures/distance_supercritical.pdf",
        "sharpness_gap": "inputs/figures/sharpness_gap.pdf",
        "script": "experiments/figures.py",
    }
    out["todo"] = [
        "The original script (run.py) uses different run lengths, outcome rules, distances and full-batch fits; its numbers (for example the subcritical 1.01% and seed 12) measure different quantities and are not reported as results. All reported numbers are from this re-implementation.",
        "Reconciliation with the preliminary results: the original script's 'near' label (19/18/18 at B=128, 20/20/20 at B=221) counts runs that neither diverged (non-finite or max|w_i| > 1e3) nor stalled (|prod w| < 0.1 and max|w_i| < 0.3); it does not apply the 1.5% criterion. The re-implementation has 19/13/19 and 20/20/20 runs that neither stalled nor diverged, and 1/1/1 and 3/0/1 near under the 1.5% rule.",
        "Release the re-implementation (experiments/), the raw trajectories (results/raw/) and the analysis scripts with a commit hash, and update the checklist before submission.",
    ]
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote results/results.json")


def count(task):
    found = {"diverged": 0, "stalled": 0, "near": 0, "elsewhere": 0}
    for i in task["runs"]:
        found[i["outcome"]] += 1
    return found


def hardware():
    import subprocess
    try:
        text = subprocess.run(["powershell", "-NoProfile", "-Command",
                               "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name; [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60).stdout.split("\n")
        return {"cpu": text[0].strip(), "ram_gb": float(text[1].strip())}
    except Exception as error:  # noqa: BLE001
        return {"error": str(error)}


if __name__ == "__main__":
    main()
