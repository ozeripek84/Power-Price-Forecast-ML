"""The forecasters. Each one walks through the days in order and returns nine quantiles for every hour.

A forecast is an array of shape (days, 24, 9). Training rows for delivery day D always end at D-1, because the
prices of D-1 are the last ones known at the gate for D.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV

from .config import QUANTILES
from .features import daily_rows, hourly_rows
from .gate import Panel

TRAIN_START = pd.Timestamp("2024-06-08")  # first day with an own wind forecast and a week of lags behind it
ERROR_DAYS = 56  # how many past days of errors turn a point forecast into quantiles


@dataclass(frozen=True)
class LearSettings:
    refit_days: int = 7
    window: int | None = None  # days of history; None means everything since the training start


@dataclass(frozen=True)
class GbmSettings:
    refit_days: int = 7
    window: int | None = None
    level: bool = True  # learn the distance from last week's mean price instead of the price itself
    n_estimators: int = 300
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 40
    colsample_bytree: float = 0.7
    subsample: float = 0.8
    reg_lambda: float = 1.0


def _blocks(days: pd.DatetimeIndex, size: int | None) -> list[pd.DatetimeIndex]:
    """Days that share one fitted model. None: fit once and never again."""
    if size is None:
        return [days]
    return [days[i : i + size] for i in range(0, len(days), size)]


def _train_days(all_days: pd.DatetimeIndex, first: pd.Timestamp, window: int | None, start=TRAIN_START):
    begin = start if window is None else max(start, first - pd.Timedelta(days=window))
    return all_days[(all_days >= begin) & (all_days < first)]


def from_errors(point: pd.DataFrame, actual: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray:
    """Quantiles from the errors of the last 56 days, hour by hour. The middle one is the point forecast."""
    errors = (actual - point).shift(1).rolling(ERROR_DAYS, min_periods=14)
    out = np.stack([(point + errors.quantile(q)).loc[days].to_numpy() for q in QUANTILES], axis=-1)
    shift = point.loc[days].to_numpy() - out[..., QUANTILES.index(0.5)]
    return np.sort(out + shift[..., None], axis=-1)


# --- step 1: the same hour last week ---


def naive(panel: Panel, market: str, days: pd.DatetimeIndex) -> np.ndarray:
    price = f"price_{market}"
    return from_errors(panel.take(price, 7), panel.target(price), days)


# --- step 2a: LEAR, one LASSO per hour on asinh-scaled inputs ---


class Scaler:
    """Median and MAD, then asinh: the usual way to tame price spikes in this literature."""

    def fit(self, x: np.ndarray) -> Scaler:
        self.mid = np.median(x, axis=0)
        mad = np.median(np.abs(x - self.mid), axis=0) * 1.4826
        self.width = np.where(mad > 1e-9, mad, np.maximum(x.std(axis=0), 1.0))
        return self

    def there(self, x):
        return np.arcsinh((x - self.mid) / self.width)

    def back(self, z):
        return np.sinh(z) * self.width + self.mid


def lear_points(
    panel: Panel, market: str, info: str, days: pd.DatetimeIndex, s: LearSettings, start=TRAIN_START
) -> pd.DataFrame:
    x = daily_rows(panel, market, info)
    y = panel.target(f"price_{market}")
    usable = x.notna().all(axis=1)
    x = x.fillna(x.median())  # only matters for a day to be forecast with a hole in its inputs
    out = pd.DataFrame(np.nan, index=days, columns=range(24))
    for block in _blocks(days, s.refit_days):
        train = _train_days(x.index, block[0], s.window, start)
        train = train[usable.loc[train] & y.loc[train].notna().all(axis=1)]
        sx, sy = Scaler().fit(x.loc[train].to_numpy()), Scaler().fit(y.loc[train].to_numpy())
        zx, zy, znew = sx.there(x.loc[train].to_numpy()), sy.there(y.loc[train].to_numpy()), None
        znew = sx.there(x.loc[block].to_numpy())
        z = np.empty((len(block), 24))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for h in range(24):
                fit = LassoCV(alphas=25, eps=3e-3, cv=5, max_iter=1500, tol=1e-3, n_jobs=4).fit(zx, zy[:, h])
                z[:, h] = fit.predict(znew)
        limit = np.abs(zy).max() + 1  # sinh explodes: never go far beyond anything seen in training
        out.loc[block] = sy.back(np.clip(z, -limit, limit))
    return out


def lear(panel: Panel, market: str, info: str, days: pd.DatetimeIndex, s=LearSettings(), start=TRAIN_START):
    early = pd.date_range(days[0] - pd.Timedelta(days=ERROR_DAYS), days[-1])  # days that only supply errors
    points = lear_points(panel, market, info, early, s, start)
    return from_errors(points, panel.target(f"price_{market}").loc[early], days)


# --- step 2b: gradient boosting, one model per quantile ---


def gbm_params(s: GbmSettings) -> dict:
    return dict(
        n_estimators=s.n_estimators, learning_rate=s.learning_rate, num_leaves=s.num_leaves,
        min_child_samples=s.min_child_samples, colsample_bytree=s.colsample_bytree, subsample=s.subsample,
        subsample_freq=1, reg_lambda=s.reg_lambda, random_state=0, n_jobs=4, verbose=-1,
    )  # fmt: skip


def gbm(
    panel: Panel,
    market: str,
    info: str,
    days: pd.DatetimeIndex,
    s: GbmSettings = GbmSettings(),
    quantiles: list[float] = QUANTILES,
    start: pd.Timestamp = TRAIN_START,
    rows: pd.DataFrame | None = None,
    target: pd.DataFrame | None = None,
    alarm: float | None = None,
) -> np.ndarray:
    """With `alarm`, look once a week and refit only when the model got worse than it used to be.

    Worse means: over the last 28 days its error, as a share of last week's-price error, is above `alarm`.
    """
    x = hourly_rows(panel, market, info) if rows is None else rows
    y = panel.target(f"price_{market}") if target is None else target
    all_days = y.index
    base = x["price_week"].to_numpy().reshape(-1, 24) if s.level else np.zeros((len(all_days), 24))
    xa, ya = x.to_numpy().reshape(len(all_days), 24, -1), y.to_numpy() - base
    where = pd.Series(np.arange(len(all_days)), index=all_days)
    out = np.empty((len(days), 24, len(quantiles)))
    fitted, at = [], 0
    for block in _blocks(days, s.refit_days if alarm is None else 7):
        if alarm is None or not fitted or _worse(out[:at], y, days[:at], alarm):
            tr = where.loc[_train_days(all_days, block[0], s.window, start)].to_numpy()
            xt, yt = xa[tr].reshape(-1, xa.shape[2]), ya[tr].ravel()
            ok = np.isfinite(yt)
            fitted = [
                lgb.LGBMRegressor(objective="quantile", alpha=q, **gbm_params(s)).fit(xt[ok], yt[ok])
                for q in quantiles
            ]
            REFITS.append(block[0])
        new = where.loc[block].to_numpy()
        for j, model in enumerate(fitted):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                got = model.predict(xa[new].reshape(-1, xa.shape[2]))
            out[at : at + len(block), :, j] = got.reshape(-1, 24) + base[new]
        at += len(block)
    return np.sort(out, axis=-1)


REFITS: list[pd.Timestamp] = []  # when the last run trained, for the retraining table


def _worse(
    done: np.ndarray, y: pd.DataFrame, days: pd.DatetimeIndex, alarm: float, look_back: int = 28
) -> bool:
    if len(days) < look_back:
        return False
    recent = days[-look_back:]
    actual = y.loc[recent].to_numpy()
    own = np.abs(actual - done[-look_back:, :, done.shape[2] // 2]).mean()
    last_week = np.abs(actual - y.shift(7).loc[recent].to_numpy()).mean()
    return bool(own / last_week > alarm)
