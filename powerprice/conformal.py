"""Rolling conformal correction of the 10-90 band (conformalized quantile regression)."""

from __future__ import annotations

import numpy as np


def widen(
    q: np.ndarray, y: np.ndarray, window: int = 60, level: float = 0.8, by_hour: bool = True
) -> np.ndarray:
    """Move both ends of the band by what the last `window` days say was missing (or too much).

    Row d only uses days before d: their prices are known at the gate. Inner deciles stay inside the new band.
    """
    score = np.maximum(q[..., 0] - y, y - q[..., -1])  # above zero: the price fell outside
    out = q.copy()
    for d in range(len(q)):
        past = score[max(0, d - window) : d]
        if len(past) < 14:
            continue
        n = len(past) if by_hour else past.size
        rank = min(1.0, np.ceil((n + 1) * level) / n)
        move = np.nanquantile(past, rank, axis=0 if by_hour else None, method="higher")
        low, high = q[d, :, 0] - move, q[d, :, -1] + move
        low, high = np.minimum(low, (low + high) / 2), np.maximum(high, (low + high) / 2)
        out[d, :, 0], out[d, :, -1] = low, high
        out[d, :, 1:-1] = np.clip(q[d, :, 1:-1], low[:, None], high[:, None])
    return out
