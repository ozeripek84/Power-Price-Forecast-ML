"""What a forecast is worth to a small battery: plan on the forecast, get paid the real price."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

POWER = 1.0  # MW
ENERGY = 2.0  # MWh
EFFICIENCY = 0.85  # round trip: what comes out of what went in


def plan(price: np.ndarray, efficiency: float = EFFICIENCY) -> np.ndarray:
    """Net sale per hour in MWh, negative when charging. At most one cycle, empty at both ends of the day."""
    n = len(price)
    eye, low = np.eye(n), np.tril(np.ones((n, n)))
    stock = np.hstack([low * efficiency, -low])  # losses are booked while charging
    a = np.vstack([stock, -stock, np.hstack([np.zeros(n), np.ones(n)]), np.hstack([eye, eye])])
    b = np.concatenate([np.full(n, ENERGY), np.zeros(n), [ENERGY], np.full(n, POWER)])
    r = linprog(
        np.concatenate([price, -price]),
        A_ub=a,
        b_ub=b,
        A_eq=stock[-1:],
        b_eq=[0],
        bounds=(0, POWER),
        method="highs",
    )
    if r.status != 0:
        raise RuntimeError(r.message)
    return r.x[n:] - r.x[:n]


def income(forecast: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """EUR per day for (days, 24) forecasts, paid at the real price."""
    return np.array([plan(f) @ a for f, a in zip(forecast, actual, strict=True)])
