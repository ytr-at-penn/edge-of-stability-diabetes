"""Edge-of-stability reproduction on the diabetes data (BMI -> disease progression).

Model: depth-5, width-1 linear network f(x) = w5 w4 w3 w2 w1 x, no bias, float64.
Loss on a batch of size B: (1/2B) sum (p x - y)^2 with p = prod(w), which equals
0.5 s_xx p^2 - s_xy p + const, where s_xx, s_xy are the (uncentred) batch moments.
So one step only needs the batch moments; all trajectories are simulated together.
"""
import numpy as np
from sklearn.datasets import load_diabetes

P = 5
REGIMES = {"subcritical": 1.975, "critical": 2.000, "supercritical": 2.025}


def load_data(drop: int = 0):
    """Standardise BMI and target once (ddof=0). With drop > 0, the `drop` BMI values with the
    largest |z| (z standardised on all 442 rows) are removed first and the rest re-standardised."""
    data = load_diabetes(scaled=False)
    bmi = data.data[:, data.feature_names.index("bmi")].astype(np.float64)
    target = data.target.astype(np.float64)
    if drop:
        z = (bmi - bmi.mean()) / bmi.std()
        order = np.argsort(-np.abs(z), kind="stable")
        keep = np.sort(order[drop:])
        bmi, target = bmi[keep], target[keep]
    x = (bmi - bmi.mean()) / bmi.std()
    y = (target - target.mean()) / target.std()
    return x, y


def constants(x, y, ratio):
    r = float(np.mean(x * y))
    lam = P * r ** (2 - 2 / P)
    return {"r": r, "lambda_star": lam, "eta": ratio / lam, "w_star": r ** (1 / P), "s_xx": float(np.mean(x * x))}


class BatchMoments:
    """Per-step batch moments. Full batch if batch is None. Otherwise each epoch is a fresh
    permutation drawn from default_rng(1000 + seed) (Generator.permuted on rows, one row per epoch),
    split into floor(N/B) batches; the last partial batch is dropped."""

    def __init__(self, x, y, batch, seed):
        self.x, self.y, self.batch = x, y, batch
        self.n = len(x)
        if batch is None:
            self.const = (float(np.mean(x * x)), float(np.mean(x * y)))
        else:
            self.rng = np.random.default_rng(1000 + seed)
            self.per_epoch = self.n // batch
            self.buffer = (np.empty(0), np.empty(0))

    def take(self, k):
        if self.batch is None:
            return np.full(k, self.const[0]), np.full(k, self.const[1])
        sxx, sxy = self.buffer
        while len(sxx) < k:
            epochs = -(-(k - len(sxx)) // self.per_epoch) + 1
            order = self.rng.permuted(np.tile(np.arange(self.n), (epochs, 1)), axis=1)
            order = order[:, : self.per_epoch * self.batch].reshape(epochs, self.per_epoch, self.batch)
            xs = self.x[order]
            sxx = np.concatenate([sxx, (xs * xs).mean(-1).ravel()])
            sxy = np.concatenate([sxy, (xs * self.y[order]).mean(-1).ravel()])
        self.buffer = (sxx[k:], sxy[k:])
        return sxx[:k], sxy[:k]


def initial_weights(seed, w_star):
    z = np.random.default_rng(seed).standard_normal(P)
    return w_star * np.exp(0.2 * z)


def others(w):
    """prod_{j != i} w_j for each i, without division (w has shape (n, P))."""
    prefix = np.ones_like(w)
    suffix = np.ones_like(w)
    for i in range(1, P):
        prefix[:, i] = prefix[:, i - 1] * w[:, i - 1]
        suffix[:, P - 1 - i] = suffix[:, P - i] * w[:, P - i]
    return prefix * suffix


def project(a, r, iterations=100):
    """Euclidean projection of a (n, P), a >= 0, onto M = {u > 0 : prod u = r} by KKT bisection
    (MacDonald et al. 2025, Appendix F): u_i = (a_i + sqrt(a_i^2 + 4 mu)) / 2 with prod u = r."""
    a = np.asarray(a, dtype=np.float64)
    r = np.broadcast_to(np.asarray(r, dtype=np.float64), a.shape[:1])
    log_r = np.log(r)

    def phi(mu):
        return np.log((a + np.sqrt(np.maximum(a * a + 4 * mu[:, None], 0.0))) / 2).sum(1) - log_r

    low = -(a * a).min(1) / 4
    with np.errstate(divide="ignore"):
        bad = phi(low) > 0
    high = np.ones(len(a))
    for _ in range(200):
        grow = phi(high) < 0
        if not grow.any():
            break
        high = np.where(grow, high * 2, high)
    for _ in range(iterations):
        middle = (low + high) / 2
        with np.errstate(divide="ignore"):
            above = phi(middle) > 0
        high = np.where(above, middle, high)
        low = np.where(above, low, middle)
    mu = (low + high) / 2
    u = (a + np.sqrt(np.maximum(a * a + 4 * mu[:, None], 0.0))) / 2
    u[bad] = np.nan
    return u


def hessian(w, s_xx, s_xy):
    """Hessian of 0.5 s_xx p^2 - s_xy p at w (n, P)."""
    n = len(w)
    grad_p = others(w)
    residual = s_xx * w.prod(1) - s_xy
    h = s_xx * grad_p[:, :, None] * grad_p[:, None, :]
    for i in range(P):
        for j in range(P):
            if i != j:
                mask = [k for k in range(P) if k not in (i, j)]
                h[:, i, j] += residual * w[:, mask].prod(1)
    return h


def sharpness(w, s_xx, s_xy):
    return np.linalg.eigvalsh(hessian(w, s_xx, s_xy))[:, -1]


def record_grid(steps):
    grid = set(range(0, min(steps, 20000) + 1, 2))
    grid.update(range(0, steps + 1, 100 if steps <= 100000 else 2000))
    grid.update(int(round(i / 2)) * 2 for i in np.geomspace(2, steps, 1500))
    grid.update([steps - 1, steps])
    return np.array(sorted(i for i in grid if 0 <= i <= steps))


def measure(w, r, w_star):
    """Distances on |w| when the number of negative weights is even, else NaN."""
    negatives = (w < 0).sum(1)
    even = (negatives % 2 == 0) & np.isfinite(w).all(1)
    a = np.abs(np.where(np.isfinite(w), w, 0.0))
    iterate = np.linalg.norm(a - w_star[:, None], axis=1)
    projected = np.full(len(w), np.nan)
    if even.any():
        u = project(a[even], r[even])
        projected[even] = np.linalg.norm(u - w_star[even, None], axis=1)
    iterate[~even] = np.nan
    return projected, iterate


def simulate(runs, steps, chunk=2000, track_stalls=False):
    """runs: list of dicts with keys x, y, batch, seed, ratio. Returns arrays of records and finals.
    With track_stalls, also returns, per run that ends with a finite |product| < 1e-3, the last step
    at which the product falls from at least 1e-3 to below 1e-3, and the batch second moment used in
    that step (to test whether stalls happen past the batch edge); None for every other run."""
    n = len(runs)
    info = [constants(i["x"], i["y"], i["ratio"]) for i in runs]
    eta = np.array([i["eta"] for i in info])
    r = np.array([i["r"] for i in info])
    w_star = np.array([i["w_star"] for i in info])
    w = np.stack([initial_weights(i["seed"], j["w_star"]) for i, j in zip(runs, info)])
    sources = [BatchMoments(i["x"], i["y"], i["batch"], i["seed"]) for i in runs]
    grid = record_grid(steps)
    is_record = np.zeros(steps + 1, dtype=bool)
    is_record[grid] = True
    slots = {int(t): k for k, t in enumerate(grid)}
    product = np.full((n, len(grid)), np.nan)
    projected = np.full((n, len(grid)), np.nan)
    iterate = np.full((n, len(grid)), np.nan)
    diverged = np.zeros(n, dtype=bool)
    stalls = [None] * n
    pending = [None] * n
    last_above = np.full(n, -1)
    previous = None

    def record(t):
        nonlocal diverged
        p = w.prod(1)
        diverged |= ~np.isfinite(p) | (np.abs(np.nan_to_num(p, nan=np.inf)) > 1e3)
        w[diverged] = np.nan
        k = slots[t]
        product[:, k] = w.prod(1)
        projected[:, k], iterate[:, k] = measure(w, r, w_star)

    with np.errstate(over="ignore", invalid="ignore"):
        record(0)
        if track_stalls:
            last_above = np.where(np.isfinite(w.prod(1)) & (np.abs(w.prod(1)) >= 1e-3), 0, -1)
        t = 0
        while t < steps:
            k = min(chunk, steps - t)
            moments = [s.take(k) for s in sources]
            sxx = np.stack([m[0] for m in moments])
            sxy = np.stack([m[1] for m in moments])
            for j in range(k):
                p = w.prod(1)
                step_sxx = sxx[:, j]
                w -= (eta * (step_sxx * p - sxy[:, j]))[:, None] * others(w)
                t += 1
                if track_stalls:
                    after = w.prod(1)
                    finite = np.isfinite(after)
                    below = finite & (np.abs(after) < 1e-3)
                    # A transition from above to below. If the run stays below, this is the stall;
                    # if it recovers and dips again, the later transition overwrites it.
                    for idx in np.flatnonzero(below & (last_above == t - 1)):
                        pending[idx] = {"step": int(t), "sxx_before": float(step_sxx[idx]),
                                        "product_before": float(p[idx]), "product_after": float(after[idx])}
                    last_above = np.where(finite & (np.abs(after) >= 1e-3), t, last_above)
                if t == steps - 1:
                    previous = w.copy()
                if is_record[t]:
                    record(t)
    final_p = w.prod(1)
    for idx in range(n):
        if track_stalls and last_above[idx] >= 0 and np.isfinite(final_p[idx]) and abs(final_p[idx]) < 1e-3:
            stalls[idx] = pending[idx]
    return {
        "info": info, "grid": grid, "product": product, "projected": projected, "iterate": iterate,
        "diverged": diverged, "final": w.copy(), "previous": previous, "stalls": stalls,
    }


def outcome(final_p, diverged, r):
    if diverged or not np.isfinite(final_p) or abs(final_p) > 1e3:
        return "diverged"
    if abs(final_p) < 1e-3:
        return "stalled"
    if abs(final_p - r) / r < 0.015:
        return "near"
    return "elsewhere"


# ---------- theory for the supercritical regime (balanced line, full batch) ----------

def balanced_derivatives(r):
    """Derivatives of l(s) = 0.5 ((a* + s/sqrt5)^5 - r)^2 at s = 0 (unit-speed balanced line)."""
    a = r ** (1 / P)
    d2 = P * a ** 8
    d3 = 12 * np.sqrt(5) * a ** 7
    d4 = 96 * a ** 6
    return d2, d3, d4


def supercritical_prediction(r, ratio):
    lam = P * r ** (2 - 2 / P)
    eta = ratio / lam
    eps = ratio - 2
    _, d3, d4 = balanced_derivatives(r)
    c = (eta / 2 * d3) ** 2 - (eta / 6) * d4
    nu = 4 * r ** (2 - 4 / P)
    return {"epsilon": eps, "c": c, "nu": nu, "eta": eta, "amplitude": float(np.sqrt(eps / c)), "rate": float(1 - eta * nu * eps / (2 * c))}


def exact_orbit(r, ratio):
    """Exact period-2 orbit of full-batch GD on the balanced line w = a 1, and the linearised
    per-step convergence rate to it (largest |eigenvalue| of the 5D two-step Jacobian, square-rooted)."""
    from scipy.optimize import brentq

    lam = P * r ** (2 - 2 / P)
    eta = ratio / lam
    a_star = r ** (1 / P)
    step = lambda a: a - eta * (a ** 5 - r) * a ** 4
    gap = lambda a: step(step(a)) - a
    guess = supercritical_prediction(r, ratio)["amplitude"] / np.sqrt(5)
    grid = np.linspace(a_star + 0.2 * guess, a_star + 3 * guess, 400)
    values = [gap(i) for i in grid]
    root = None
    for i in range(len(grid) - 1):
        if np.sign(values[i]) != np.sign(values[i + 1]):
            root = brentq(gap, grid[i], grid[i + 1], xtol=1e-15)
            break
    a1, a2 = root, step(root)
    amplitude = 0.5 * np.sqrt(5) * abs(a1 - a2)
    jac = lambda a: np.eye(P) - eta * hessian(np.full((1, P), a), 1.0, r)[0]
    two = jac(a2) @ jac(a1)
    rate = float(np.sqrt(np.max(np.abs(np.linalg.eigvals(two)))))
    return {"a1": float(a1), "a2": float(a2), "amplitude": float(amplitude), "rate": rate}
