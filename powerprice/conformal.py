"""Rolling conformal correction of the 10-90 band (conformalized quantile regression)."""

from __future__ import annotations

import numpy as np

WINDOW = 60  # days


def missing(q: np.ndarray, y: np.ndarray, level: float = 0.8, by_hour: bool = True) -> np.ndarray:
    """How far both ends of the band would have had to move on these days to hold `level` of the prices."""
    score = np.maximum(q[..., 0] - y, y - q[..., -1])  # above zero: the price fell outside
    n = len(score) if by_hour else score.size
    rank = min(1.0, np.ceil((n + 1) * level) / n)
    return np.nanquantile(score, rank, axis=0 if by_hour else None, method="higher")


def move(q: np.ndarray, by: np.ndarray) -> np.ndarray:
    """One day of quantiles (24, 9) with both ends moved; the inner deciles stay inside the new band."""
    low, high = q[:, 0] - by, q[:, -1] + by
    low, high = np.minimum(low, (low + high) / 2), np.maximum(high, (low + high) / 2)
    return np.column_stack([low, np.clip(q[:, 1:-1], low[:, None], high[:, None]), high])


def widen(
    q: np.ndarray, y: np.ndarray, window: int = WINDOW, level: float = 0.8, by_hour: bool = True
) -> np.ndarray:
    """Move the band of every day by what the last `window` days say was missing (or too much).

    Row d only uses days before d: their prices are known at the gate.
    """
    out = q.copy()
    for d in range(14, len(q)):
        past = slice(max(0, d - window), d)
        out[d] = move(q[d], missing(q[past], y[past], level, by_hour))
    return out
