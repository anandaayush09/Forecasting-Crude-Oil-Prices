"""Forecast-comparison tests."""

import numpy as np
from scipy import stats


def dm_better_p(loss_benchmark, loss_model, h: int) -> float:
    """One-sided p-value that the model has the lower expected loss than the benchmark.

    Built on `dm_hln`, which is two-sided: half its p when the model has the lower mean loss, one minus
    half otherwise (so a model that is clearly worse gets a p near 1). NaN if the loss difference has zero
    variance. 1 minus this value is the one-sided p that the model is worse.
    """
    stat, p = dm_hln(loss_benchmark, loss_model, h)
    if not np.isfinite(p):
        return float("nan")
    return p / 2 if stat > 0 else 1 - p / 2


def dm_hln(loss_a, loss_b, h: int, kernel: str = "rectangular") -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    d = loss_a - loss_b. The statistic is positive when forecast b has the lower average loss.
    The variance of mean(d) uses the first h autocovariances (h-step forecasts overlap, so the
    differences are autocorrelated). The p-value is two-sided from a t distribution with n-1 d.f.
    Pairs with a NaN in either loss are dropped. Returns (nan, nan) if d has zero variance.

    kernel: "rectangular" (default) weights the first h autocovariances equally and applies the HLN
    correction. "bartlett" uses Bartlett weights 1 - k / h (Newey-West), which keep the variance
    non-negative and are less noisy when h is large (for example 66 days); the HLN factor was derived for
    the rectangular kernel, so it is not applied, and the p-value still uses a t distribution with n-1 d.f.
    """
    if kernel not in ("rectangular", "bartlett"):
        raise ValueError("kernel must be 'rectangular' or 'bartlett'")
    a, b = np.asarray(loss_a, dtype=float), np.asarray(loss_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("loss_a and loss_b must be 1-D arrays of equal length")
    if h < 1:
        raise ValueError("h must be at least 1")

    keep = ~(np.isnan(a) | np.isnan(b))
    d = (a - b)[keep]
    n = len(d)
    if n <= 3 * h:
        raise ValueError(f"need more than 3 * h = {3 * h} usable pairs, got {n}")
    dbar = d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[: n - k] - dbar)) for k in range(h)]
    weights = np.ones(h) if kernel == "rectangular" else 1 - np.arange(h) / h
    var = (gamma[0] + 2 * sum(w * g for w, g in zip(weights[1:], gamma[1:], strict=True))) / n
    if not var > 1e-18:
        return float("nan"), float("nan")

    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) if kernel == "rectangular" else 1.0
    stat = dbar / np.sqrt(var) * hln
    p = 2 * (1 - stats.t.cdf(abs(stat), n - 1))
    return float(stat), float(p)


def fixed_m(n: int, power: float = 1 / 3) -> int:
    """Daniell bandwidth floor(n ** power) for a series of n loss differences."""
    return int(
        np.floor(n**power + 1e-9)
    )  # the offset keeps exact roots such as 1000 ** (1/3) whole


def _fixed_m_stat(d: np.ndarray, m: int) -> np.ndarray:
    """sqrt(T) * mean(d) / Daniell long-run standard deviation, along the last axis; NaN if d is constant."""
    n = d.shape[-1]
    dft = np.fft.rfft(d, axis=-1)[..., 1 : m + 1]
    var = (
        np.mean(np.abs(dft) ** 2, axis=-1) / n
    )  # 2 pi times the mean of the first m periodogram ordinates
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(var > 1e-18, np.sqrt(n) * d.mean(axis=-1) / np.sqrt(var), np.nan)


def dm_fixed_m(loss_a, loss_b, m: int | None = None) -> tuple[float, float]:
    """Diebold-Mariano test with the fixed-smoothing variance of Coroneo and Iacone (2020).

    d = loss_a - loss_b, in the order of the forecast origins. The statistic is positive when forecast b has
    the lower average loss. The long-run variance of d is estimated from the first m periodogram ordinates
    (Daniell kernel), which cannot be negative, and the two-sided p-value is from a t distribution with 2m
    d.f. Recommended for overlapping forecasts by Harvey, Leybourne and Whitehouse (2017). m defaults to
    floor(T ** (1/3)). Pairs with a NaN in either loss are dropped. Returns (nan, nan) if d is constant.
    """
    a, b = np.asarray(loss_a, dtype=float), np.asarray(loss_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("loss_a and loss_b must be 1-D arrays of equal length")
    d = (a - b)[~(np.isnan(a) | np.isnan(b))]
    n = len(d)
    m = fixed_m(n) if m is None else m
    if not 1 <= m <= (n - 1) // 2:
        raise ValueError(f"m must be between 1 and {(n - 1) // 2} for {n} usable pairs, got {m}")
    stat = float(_fixed_m_stat(d, m))
    return (
        (stat, float(2 * stats.t.sf(abs(stat), 2 * m)))
        if np.isfinite(stat)
        else (stat, float("nan"))
    )


def dm_fixed_m_better_p(loss_benchmark, loss_model, m: int | None = None) -> float:
    """One-sided p-value, from `dm_fixed_m`, that the model has the lower expected loss than the benchmark."""
    a, b = np.asarray(loss_benchmark, dtype=float), np.asarray(loss_model, dtype=float)
    stat, _ = dm_fixed_m(a, b, m)
    m = fixed_m(int((~(np.isnan(a) | np.isnan(b))).sum())) if m is None else m
    return float(stats.t.sf(stat, 2 * m))


def dm_fixed_m_size(
    n: int, h: int, m: int, reps: int = 20000, seed: int = 0, level: float = 0.05
) -> float:
    """How often the one-sided `dm_fixed_m` test rejects a true null, by simulation.

    The loss differences are moving averages of h independent normals, the dependence that overlapping
    h-step forecasts produce, over n origins.
    """
    rng = np.random.default_rng(seed)
    critical = stats.t.ppf(1 - level, 2 * m)
    rejected = 0
    for start in range(0, reps, 500):
        e = rng.standard_normal((min(500, reps - start), n + h))
        total = np.cumsum(e, axis=1)
        rejected += int((_fixed_m_stat(total[:, h:] - total[:, :-h], m) > critical).sum())
    return rejected / reps


def select_fixed_m(n: int, h: int, limit: float = 0.07, **kwargs) -> tuple[int | None, float]:
    """Bandwidth for n origins at horizon h after a size check, and the simulated size at that bandwidth.

    floor(n ** (1/3)) is used if it rejects a true null at most `limit` of the time at the nominal 5 percent
    level, otherwise floor(n ** (1/4)). If that is still too high, the bandwidth is None and no significance
    claim should be made. `kwargs` go to `dm_fixed_m_size`.
    """
    for power in (1 / 3, 1 / 4):
        m = fixed_m(n, power)
        size = dm_fixed_m_size(n, h, m, **kwargs)
        if size <= limit:
            return m, size
    return None, size
