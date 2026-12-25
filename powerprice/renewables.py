"""Our own wind and solar forecast for Germany, made from weather that is public before the gate.

The grid operators' forecast arrives at 18:00, six hours too late. This one is weaker but honest: gradient
boosting from the 00:00 UTC weather run to measured generation, refitted every month on days already measured.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import OWN_FORECAST, PLACES, WEATHER_START
from .data import load
from .gate import published_at

WARM_UP_DAYS = 60
PARAMS = dict(
    n_estimators=250, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
    subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4, random_state=0,
)  # fmt: skip


def power_curve(speed: np.ndarray) -> np.ndarray:
    """Share of rated power of a typical turbine at this wind speed (m/s at 100 m)."""
    return np.where(speed > 25, 0.0, np.clip((speed**3 - 3**3) / (12.5**3 - 3**3), 0, 1))


def _weather_rows(tables: dict[str, pd.DataFrame], kind: str) -> pd.DataFrame:
    places = [p[0] for p in PLACES if p[0].startswith("de_")]
    cols = {}
    for p in places:
        if kind == "wind":
            cols[f"curve_{p}"] = power_curve(tables[f"wind_{p}"].to_numpy()).ravel()
        else:
            cols[f"sun_{p}"] = tables[f"sun_{p}"].to_numpy().ravel()
            if p in ("de_east", "de_southeast"):
                cols[f"temp_{p}"] = tables[f"temp_{p}"].to_numpy().ravel()
    index = tables[f"wind_{places[0]}"].index
    x = pd.DataFrame(cols, index=pd.MultiIndex.from_product([index, range(24)], names=["day", "hour"]))
    x["mean"] = x.mean(axis=1)
    x["hour"] = x.index.get_level_values("hour")
    x["season"] = np.cos(2 * np.pi * index.day_of_year.to_numpy() / 365.25).repeat(24)
    return x


def own_forecast(tables: dict[str, pd.DataFrame], kind: str) -> pd.DataFrame:
    """Walk forward month by month. NaN until there are enough measured days to learn from."""
    actual = tables[f"{kind}_actual_de"]
    x = _weather_rows(tables, kind)
    days = actual.index
    out = pd.DataFrame(np.nan, index=days, columns=range(24))
    first = WEATHER_START + pd.Timedelta(days=WARM_UP_DAYS)
    # generation is learned as a share of the highest hour of the past year, so new turbines and panels count
    top = actual.max(axis=1).rolling(365, min_periods=60).max()
    settled = published_at(f"{kind}_actual_de", days[0]) - days[0]  # how long a day takes to be measured
    known_top = top.shift(settled.days + 1)
    share = actual.div(known_top, axis=0)
    for start in pd.date_range(first.replace(day=1) + pd.offsets.MonthBegin(1), days[-1], freq="MS"):
        month = days[(days >= start) & (days < start + pd.offsets.MonthBegin(1))]
        train = days[(days >= WEATHER_START) & (days <= start - pd.Timedelta(days=settled.days + 1))]
        y = share.loc[train].to_numpy().ravel()
        xt = x.loc[(train, slice(None)), :]
        ok = np.isfinite(y) & np.isfinite(xt["mean"].to_numpy())
        model = lgb.LGBMRegressor(objective="l1", **PARAMS).fit(xt[ok], y[ok])
        got = model.predict(x.loc[(month, slice(None)), :]).reshape(-1, 24)
        got[~np.isfinite(x.loc[(month, slice(None)), "mean"].to_numpy().reshape(-1, 24))] = np.nan
        out.loc[month] = np.clip(got, 0, None) * known_top.loc[month].to_numpy()[:, None]
    return out


def rebuild() -> None:
    """Write the forecast to the repository, one row per hour in whole megawatts."""
    tables = load(weather=True)
    out = pd.DataFrame({f"{k}_own_de": own_forecast(tables, k).stack() for k in ("wind", "solar")})
    out.index.names = ["day", "hour"]
    OWN_FORECAST.parent.mkdir(exist_ok=True)
    out.dropna().round().astype("int32").to_parquet(OWN_FORECAST, compression="zstd")
