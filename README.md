# Edge-of-stability convergence rates on real data: code and results

Code and result files for *Edge-of-Stability Convergence Rates on Real Data: Testing the Three-Regime Theory on the Diabetes Dataset, with a Minibatch Comparison* (Tianruo You and Boyuan Yang). The paper is in `paper/main.pdf`. It is a course project written in the format of a NeurIPS paper and has not been peer reviewed.

Every number, table and figure in the paper comes from the re-implementation in `experiments/` and is recorded in `results/results.json`, together with its definition, its source file and the script that computed it.

The original script that produced the authors' preliminary results is included unchanged in `original/`. The paper does not use its numbers, because they measure different quantities. See [Original script](#original-script) below and the appendix section "Original script" of the paper.

## Contents

| Path | Content |
| --- | --- |
| `experiments/eos.py` | Data loading and standardisation, the GD/SGD simulator, projection by bisection, outcome rules, sharpness and theory constants |
| `experiments/run_all.py` | Main sweep: full batch and batch sizes 32, 64, 128 and 221 at ηλ* = 1.975, 2.000 and 2.025, with 20 seeds; also the outlier check (5, 10 or 20 rows removed) |
| `experiments/control.py` | Below-edge control at ηλ* = 1.5 |
| `experiments/stall_check.py` | Batch second moment at the step before each terminal stall |
| `experiments/analyse.py` | Fits, outcome counts, Wilson intervals and window errors; writes `results/results.json` |
| `experiments/figures.py` | The four figure panels in `inputs/figures/` |
| `results/results.json` | Every reported number |
| `results/sweep.json` | Per-run summaries of the main sweep and run metadata (versions, timing) |
| `results/control.json`, `results/stalls.json` | Below-edge control and stall check |
| `results/figure_notes.json` | Run counts used in each figure |
| `results/raw/*.json` | Per-task summaries of the sweep |
| `inputs/figures/*.pdf` | The figures in the paper |
| `original/run.py`, `original/results.json` | The original script, unchanged, and its result file |
| `paper/main.pdf` | The paper |
| `paper/main.tex`, `paper/references.bib`, `paper/neurips_2026.sty`, `paper/figures/` | LaTeX source of the paper, with the official NeurIPS 2026 style file and copies of the figures |

The raw trajectory records `results/raw/*.npz` (161 MB) are not included. `run_all.py` and `control.py` regenerate them, and `analyse.py` and `figures.py` need them.

## Install

Python 3.12.3, CPU only.

```
python -m venv .venv
.venv\Scripts\activate          # POSIX: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

Run from this directory, in this order:

```
python -m experiments.run_all       # main sweep and outlier check, 4 processes
python -m experiments.control       # below-edge control
python -m experiments.stall_check   # stall diagnostic
python -m experiments.analyse       # writes results/results.json; reads the outputs of the three steps above
python -m experiments.figures       # writes inputs/figures/*.pdf
```

`run_all.py` skips a task whose `results/raw/<task>.json` and `results/raw/<task>.npz` both exist. Because the `.npz` files are not shipped, a fresh copy runs every task.

All runs use fixed seeds, float64 arithmetic and one BLAS thread per process. Initialisation uses `numpy.random.default_rng(s)` and the batch order uses `default_rng(1000 + s)`, for s = 0, ..., 19.

Wall-clock times on an AMD Ryzen 7 H 260 (16 logical processors, 31.3 GB RAM, no GPU), Windows 11, Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2:

| Step | Wall time |
| --- | ---: |
| `run_all` | 18.6 min (4 processes) |
| `control` | 2.3 min |
| `stall_check` | 4.4 min |
| `analyse` | 7 s |
| `figures` | 3 s |

On 2026-12-04 a fresh copy containing only `experiments/` was run through all five steps on the same machine. It reproduced every value in `results/results.json`, `sweep.json`, `control.json`, `stalls.json`, `figure_notes.json` and `raw/*.json` bit for bit, apart from timing fields. `run_all` took 23.5 min in that run because other work was running at the same time. Later the same day, the wording of the stall-check definition was corrected. A fresh copy of the corrected code then reran `stall_check` and reproduced `results/stalls.json` exactly, apart from the wall time.

## Build the paper

```
cd paper
latexmk -pdf main.tex     # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The figures in `paper/figures/` are copies of `inputs/figures/`, which `experiments/figures.py` writes.

## Where each reported number comes from

All keys below are in `results/results.json`.

| Paper | Key |
| --- | --- |
| Data constants r, λ*, w*, η and 2/η | `data` |
| Table 1, subcritical (rate, prediction, error, seeds within 1.5%, limit sharpness, final projected distance) | `fullbatch.subcritical` |
| Table 1, critical (exponent, error, earlier window) | `fullbatch.critical` |
| Table 1, supercritical (amplitude, rate, predictions, exact orbit, constants c and ν) | `fullbatch.supercritical` |
| Table 2 and the detailed outcome table (counts, Wilson intervals, window errors) | `minibatch.<batch>.<ηλ*>` |
| Wilson interval table (every count k out of 20) | `experiments.analyse.wilson(k, 20)`; the intervals of the counts in the main sweep are also in `minibatch.<batch>.<ηλ*>.outcome_intervals` |
| Minibatch iterate distances, sharpness gaps and runs at machine precision | `minibatch.<batch>.<ηλ*>` |
| Below-edge control table and batch-edge fractions | `control` |
| Stall mechanism (past-edge fractions at the step before a stall) | `stalls` |
| Outlier check (every changed setting) | `outliers.drop5`, `outliers.drop10`, `outliers.drop20` |
| Full-batch sharpness gaps and iterate distances | `fullbatch.<regime>.sharpness_gap`, `fullbatch.<regime>.iterate_distance` |
| Compute statement | `compute` (main sweep), `control.meta`, `stalls.meta` |
| Figures (run counts in the legends) | `results/figure_notes.json` |

## Definitions

- **Data.** BMI and the progression score from `sklearn.datasets.load_diabetes(scaled=False)`, N = 442. Both are standardised once on all rows (population standard deviation). r = mean(xy), λ* = 5r^1.6 and w* = r^(1/5).
- **Model.** f(x) = w5···w1 x with loss (1/2B) Σ (f(x) − y)². Initialisation w_i = w* exp(0.2 z_i). Step size η = (ηλ*)/λ*.
- **Run lengths.** 1×10⁵ steps at ηλ* = 1.975 and 2.025 and 2×10⁶ at 2.000, for both full batch and minibatches. The control uses 1×10⁵ steps.
- **Outcomes** (final iterate). A run is diverged if it is non-finite or |∏w| > 10³ at any recorded step, and stalled if |∏w| < 10⁻³. It is near if |∏w − r|/r < 1.5%, and elsewhere otherwise.
- **Distances.** The projected distance is ‖u − w*1‖, where u is the Euclidean projection of |w| onto {∏u = r}, computed by KKT bisection. The iterate distance is ‖|w| − w*1‖.
- **Final-window relative product error.** The mean of |∏w − r|/r over the recorded steps in the final 10% of a run. Non-finite values are dropped, so a run that diverged before the window has no value and is left out of the mean over seeds.
- **Stall check.** `stall_check.py` reruns batch sizes 32, 64 and 128 for 1×10⁵ steps at every step size. For each run that ends stalled it records the batch second moment used in the step at which |∏w| last falls below 10⁻³. At ηλ* = 2.000 it therefore covers only the batch-128 stall that occurs before step 1×10⁵; the other six happen later in the 2×10⁶-step main sweep.
- **±.** The sample standard deviation over the counted seeds.

## Original script

`original/run.py` is the original script, unchanged. Its SHA-256 is `9b0207f6eb54540d512362eea83fe18037e71b5c0bb8080f4966cd2a70db2e74`. It produced the preliminary results, and `original/results.json` is its output.

To rerun it, run `python run.py` inside `original/`. It takes about 3 minutes and overwrites `results.json` there, so run it in a copy to keep the shipped file.

It uses the same data, standardisation, model, initialisation, seeds and step sizes as the re-implementation. The differences are:

| | `original/run.py` | Re-implementation |
| --- | --- | --- |
| Minibatch run length | 2×10⁵ steps in every regime | 1×10⁵ steps (2×10⁶ at ηλ* = 2.000) |
| Diverged | Non-finite or max\|w_i\| > 10³ | Non-finite or \|∏w\| > 10³ |
| Stalled | \|∏w\| < 0.1 and max\|w_i\| < 0.3 | \|∏w\| < 10⁻³ |
| "Near the solution set" | Neither diverged nor stalled | \|∏w − r\|/r < 1.5% |
| Minibatch distance | Iterate distance averaged over the final 10% of recorded steps, ± standard error | Iterate and projected distance at the final iterate, ± sample SD, and the final-window product error |
| Subcritical fit | Decay rate of the iterate distance towards its final value | Decay rate of \|∏w − r\| against the linearised rate |
| Critical fit | Iterate distance on [2×10⁵, 2×10⁶] | Projected distance on the same window |
| Supercritical prediction | Amplitude √5·w*·(ε/112)^½; rate ε/28 of the distance to the balanced line | Amplitude (ε/c)^½; rate 1 − ηνε/(2c); and the exact period-two orbit |

With its own definitions the original script gives the following errors:

- subcritical: 1.01%, with 19 of 20 seeds within 1.5%; seed 12 is the exception, and the error is 0.03% without it
- critical: 0.83%
- supercritical: 0.28% for the amplitude and 0.21% for the rate

Its minibatch "near" counts are 19, 18 and 18 at batch size 128 and 20, 20 and 20 at batch size 221. These count runs that neither diverged nor stalled.

The re-implementation has 19, 13 and 19 such runs at batch size 128 and 20, 20 and 20 at batch size 221. Under the 1.5% criterion it has 1, 1 and 1 near runs at batch size 128 and 3, 0 and 1 at batch size 221.

## Licence

The code is released under the MIT licence (`LICENSE`). The diabetes data are by Efron, Hastie, Johnstone and Tibshirani (2004), loaded through scikit-learn (BSD 3-Clause).
