"""Scores, tests and intervals. Arrays are (days, 24, 9) for forecasts and (days, 24) for prices."""

from __future__ import annotations

import numpy as np
from scipy import stats

from .config import QUANTILES

MID = QUANTILES.index(0.5)


def mae(q: np.ndarray, y: np.ndarray) -> float:
    return float(np.nanmean(np.abs(y - q[..., MID])))


def pinball(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pinball loss averaged over the nine deciles, times two: a discrete CRPS in EUR/MWh."""
    e = y[..., None] - q
    levels = np.array(QUANTILES)
    return 2 * np.maximum(levels * e, (levels - 1) * e).mean(axis=-1)


def crps(q, y) -> float:
    return float(np.nanmean(pinball(q, y)))


def coverage(q, y) -> float:
    """Share of hours inside the 10-90 band. It should be 0.80."""
    ok = np.isfinite(y)
    return float(((y >= q[..., 0]) & (y <= q[..., -1]))[ok].mean())


def width(q) -> float:
    return float((q[..., -1] - q[..., 0]).mean())


def reliability(q, y) -> list[float]:
    """For every decile: the share of hours that ended below it."""
    ok = np.isfinite(y)
    return [float((y <= q[..., j])[ok].mean()) for j in range(q.shape[-1])]


def calibration_error(q, y) -> float:
    """Mean distance between the promised and the observed share, over the nine deciles."""
    return float(np.mean(np.abs(np.array(reliability(q, y)) - np.array(QUANTILES))))


def daily_mae(q, y) -> np.ndarray:
    return np.nanmean(np.abs(y - q[..., MID]), axis=1)


def diebold_mariano(a: np.ndarray, b: np.ndarray, lags: int = 7) -> float:
    """Two-sided p-value for equal daily losses, with a Newey-West variance over one week."""
    d = a - b
    d = d[np.isfinite(d)]
    n, m = len(d), d.mean()
    c = d - m
    var = c @ c / n + 2 * sum((1 - k / (lags + 1)) * (c[k:] @ c[:-k]) / n for k in range(1, lags + 1))
    if var <= 0:
        return 1.0
    return float(2 * stats.t.sf(abs(m / np.sqrt(var / n)), n - 1))


def block_interval(a, b, block: int = 7, draws: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a-b with a 95% interval from resampling whole weeks of days."""
    d = a - b
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(d) - block + 1, size=(draws, int(np.ceil(len(d) / block))))
    picks = (starts[..., None] + np.arange(block)).reshape(draws, -1)[:, : len(d)]
    means = d[picks].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm's correction for looking at several comparisons at once."""
    order = sorted(p, key=p.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * p[k]))
        out[k] = running
    return out


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index: above 0.2 is usually read as a real shift."""
    expected, actual = expected[np.isfinite(expected)], actual[np.isfinite(actual)]
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1])
    e = np.bincount(np.searchsorted(edges, expected), minlength=bins) / len(expected)
    a = np.bincount(np.searchsorted(edges, actual), minlength=bins) / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())
