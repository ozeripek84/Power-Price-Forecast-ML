"""Negative controls. All of them run on the validation period; the test period is not spent on them."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd

from . import foundation, models
from .backtest import settings
from .config import RESULTS, VALIDATION
from .features import hourly_rows
from .gate import Panel
from .metrics import mae

DAYS = pd.date_range(*VALIDATION)
MARKET = "de"


def _settings() -> models.GbmSettings:
    return models.GbmSettings(**settings().get("gbm", {}))


def _median(tables, info="gate", days=DAYS, **kw) -> np.ndarray:
    panel = Panel(tables, allow_after_gate=info not in ("gate", "prices"))
    return models.gbm(panel, MARKET, info, days, _settings(), quantiles=[0.5], **kw)


def _mae(tables, q) -> float:
    return float(np.abs(q[..., 0] - tables[f"price_{MARKET}"].loc[DAYS].to_numpy()).mean())


def shuffle_days(t: pd.DataFrame, rng, within_month: bool) -> pd.DataFrame:
    """Whole days change places, so every day keeps a realistic shape but belongs to another date."""
    order = np.arange(len(t))
    groups = t.index.to_period("M").asi8 if within_month else np.zeros(len(t))
    for g in np.unique(groups):
        where = np.flatnonzero(groups == g)
        order[where] = rng.permutation(where)
    return pd.DataFrame(t.to_numpy()[order], index=t.index, columns=t.columns)


def gbm_controls(tables) -> dict:
    rng = np.random.default_rng(0)
    price = f"price_{MARKET}"
    y = tables[price]
    out = {
        "last_week": mae(models.naive(Panel(tables), MARKET, DAYS), y.loc[DAYS].to_numpy()),
        "prices": _mae(tables, _median(tables, "prices")),
        "gate": _mae(tables, _median(tables)),
        "evening": _mae(tables, _median(tables, "evening")),
        "actual_generation": _mae(tables, _median(tables, "actual")),
    }
    # labels: the prices of the training days change places, the inputs stay where they are
    rows = hourly_rows(Panel(tables), MARKET, "gate")
    shuffled = y.copy()
    past = y.index >= models.TRAIN_START
    shuffled.loc[past] = shuffle_days(y.loc[past], rng, within_month=False)
    out["shuffled_labels"] = _mae(tables, _median(tables, rows=rows, target=shuffled))
    recent_mean = y.shift(1).rolling(7).mean().mean(axis=1).loc[DAYS].to_numpy()[:, None]
    out["last_weeks_mean"] = float(np.abs(y.loc[DAYS].to_numpy() - recent_mean).mean())
    # weather: our wind and solar forecast of another day of the same month
    mixed = tables | {
        k: shuffle_days(tables[k], rng, within_month=True) for k in ("wind_own_de", "solar_own_de")
    }
    out["weather_of_another_day"] = _mae(tables, _median(mixed))
    # the answer itself as an input, with the gate switched off
    leaky = rows.assign(leak=y.to_numpy().ravel())
    out["price_of_the_day_itself"] = _mae(tables, _median(tables, rows=leaky))
    out |= random_split(tables, rows)
    return out


def quality(tables) -> float:
    """For CI: one training, four weeks of October 2025 (a validation month), against last week's price."""
    days = pd.date_range("2025-10-01", periods=28)
    q = models.gbm(Panel(tables), MARKET, "gate", days, dataclasses.replace(_settings(), refit_days=28))
    y = tables[f"price_{MARKET}"]
    base = np.abs(y - y.shift(7)).loc[days].to_numpy().mean()
    return mae(q, y.loc[days].to_numpy()) / float(base)


def random_split(tables, rows) -> dict:
    """The usual mistake: hold out random hours or random days instead of the future."""
    import lightgbm as lgb

    s, price = _settings(), tables[f"price_{MARKET}"]
    days = pd.date_range(models.TRAIN_START, VALIDATION[1])
    x = rows.loc[(days, slice(None)), :]
    base = x["price_week"].to_numpy() if s.level else 0.0
    y = price.loc[days].to_numpy().ravel()
    day = np.repeat(np.arange(len(days)), 24)
    rng, inside = np.random.default_rng(0), day >= len(days) - len(DAYS)
    folds = {"random_hours": rng.integers(0, 5, len(y)), "random_days": rng.integers(0, 5, len(days))[day]}
    out = {}
    for name, fold in folds.items():
        got = np.empty(len(y))
        for k in range(5):
            m = lgb.LGBMRegressor(objective="quantile", alpha=0.5, **models.gbm_params(s))
            m.fit(x[fold != k], (y - base)[fold != k])
            got[fold == k] = m.predict(x[fold == k])
        out[name] = float(np.abs(got + base - y)[inside].mean())
    return out


def foundation_controls(tables, name: str) -> dict:
    """Give the ready-made model the wrong history, and let it read its neighbours in the batch."""
    pipeline, panel = foundation.load_model(name), Panel(tables)
    context = foundation.context_days(settings(), name)
    y = tables[f"price_{MARKET}"].loc[DAYS].to_numpy()

    def error(share_batch=False, history=None):
        items = foundation.make_inputs(panel, MARKET, None, DAYS, context, history)
        return mae(foundation.predict(pipeline, items, share_batch=share_batch), y)

    return {
        "own_history": error(),
        "history_of_southern_norway": error(history="price_no2"),
        "days_share_a_batch": error(share_batch=True),
    }


def run(tables, name: str) -> None:
    out = gbm_controls(tables) if name == "gbm" else foundation_controls(tables, name)
    path = RESULTS / "controls" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: round(v, 3) for k, v in out.items()}, indent=1) + "\n")
    print(path.read_text())
