"""Turn the panel into model inputs. All series pass the gate check in Panel.take()."""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from .gate import Panel

# Which column fills which slot. "gate" is what a bidder has at noon. The others exist to measure mistakes.
INFO_SETS = {
    "de": {
        "prices": {"load": "load_fc_de"},
        "gate": {"load": "load_fc_de", "wind": "wind_own_de", "solar": "solar_own_de"},
        "evening": {"load": "load_fc_de", "wind": "wind_tso_de", "solar": "solar_tso_de"},
        "actual": {"load": "load_fc_de", "wind": "wind_actual_de", "solar": "solar_actual_de"},
    },
    "be": {
        "prices": {"load": "load_fc_be"},
        "gate": {
            "load": "load_fc_be", "wind": "wind_11h_be", "solar": "solar_11h_be",
            "load_n": "load_fc_de", "wind_n": "wind_own_de", "solar_n": "solar_own_de",
        },
        # only the Belgian forecast changes: same operator, same method, six or seven hours later
        "evening": {
            "load": "load_fc_be", "wind": "wind_18h_be", "solar": "solar_18h_be",
            "load_n": "load_fc_de", "wind_n": "wind_own_de", "solar_n": "solar_own_de",
        },
        # what a study gets when it takes the usual published forecasts of both countries
        "evening_both": {
            "load": "load_fc_be", "wind": "wind_18h_be", "solar": "solar_18h_be",
            "load_n": "load_fc_de", "wind_n": "wind_tso_de", "solar_n": "solar_tso_de",
        },
        "actual": {
            "load": "load_fc_be", "wind": "wind_actual_be", "solar": "solar_actual_be",
            "load_n": "load_fc_de", "wind_n": "wind_actual_de", "solar_n": "solar_actual_de",
        },
    },
}  # fmt: skip
HONEST = ("prices", "gate")


def slots(market: str, info: str) -> dict[str, str]:
    return INFO_SETS[market][info]


def exogenous(panel: Panel, market: str, info: str, lag: int = 0) -> dict[str, pd.DataFrame]:
    """Forecast inputs for day D-lag, short gaps filled from the same day or the day before."""
    out = {}
    for slot, column in slots(market, info).items():
        t = panel.take(column, lag).interpolate(axis=1, limit=3, limit_direction="both")
        out[slot] = t.fillna(t.shift(1), limit=1)
    if {"wind", "solar"} <= out.keys():
        out["residual"] = out["load"] - out["wind"] - out["solar"]
        if "wind_n" in out:
            out["residual_n"] = out["load_n"] - out["wind_n"] - out["solar_n"]
    return out


def calendar(days: pd.DatetimeIndex, market: str) -> pd.DataFrame:
    closed = holidays.country_holidays(market.upper(), years=range(days[0].year, days[-1].year + 1))
    angle = 2 * np.pi * days.day_of_year.to_numpy() / 365.25
    return pd.DataFrame(
        {
            "weekday": days.day_of_week,
            "holiday": [int(d.date() in closed) for d in days],
            "season_sin": np.sin(angle),
            "season_cos": np.cos(angle),
        },
        index=days,
    )


def hourly_rows(panel: Panel, market: str, info: str) -> pd.DataFrame:
    """One row per delivery hour, for gradient boosting."""
    price = f"price_{market}"
    days = panel.tables[price].index
    p = {k: panel.take(price, k) for k in (1, 2, 3, 7)}
    week = sum(panel.take(price, k).mean(axis=1) for k in range(1, 8)) / 7
    cols: dict[str, np.ndarray] = {"hour": np.tile(np.arange(24), len(days))}
    for k, t in p.items():
        cols[f"price_d{k}"] = t.to_numpy().ravel()
    y = p[1]
    for name, s in {
        "price_d1_min": y.min(axis=1), "price_d1_max": y.max(axis=1), "price_d1_mean": y.mean(axis=1),
        "price_d1_last": y[23], "price_week": week,
    }.items():  # fmt: skip
        cols[name] = s.to_numpy().repeat(24)
    for name, s in calendar(days, market).items():
        cols[name] = s.to_numpy().repeat(24)
    today, before = exogenous(panel, market, info), exogenous(panel, market, info, lag=1)
    for slot, t in today.items():
        cols[slot] = t.to_numpy().ravel()
        cols[f"{slot}_mean"] = t.mean(axis=1).to_numpy().repeat(24)
        cols[f"{slot}_change"] = (t - before[slot]).to_numpy().ravel()
    if "residual" in today:
        cols["residual_rank"] = today["residual"].rank(axis=1).to_numpy().ravel()
    index = pd.MultiIndex.from_product([days, range(24)], names=["day", "hour_"])
    return pd.DataFrame(cols, index=index)


def daily_rows(panel: Panel, market: str, info: str) -> pd.DataFrame:
    """One row per delivery day with all 24 hours side by side, for the LASSO model (LEAR)."""
    price = f"price_{market}"
    parts = {f"price_d{k}": panel.take(price, k) for k in (1, 2, 3, 7)}
    for lag in (0, 1, 7):
        for slot, t in exogenous(panel, market, info, lag).items():
            if not slot.startswith("residual"):  # a sum of the others: adds nothing to a linear model
                parts[f"{slot}_d{lag}"] = t
    x = pd.concat({k: v for k, v in parts.items()}, axis=1)
    x.columns = [f"{a}_h{b}" for a, b in x.columns]
    cal = calendar(x.index, market)
    dummies = pd.get_dummies(cal["weekday"], prefix="weekday", dtype=float)
    return pd.concat([x, dummies, cal[["holiday", "season_sin", "season_cos"]]], axis=1)
