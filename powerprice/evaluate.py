"""Turn stored forecasts into the numbers of the README."""

from __future__ import annotations

import json

import holidays
import numpy as np
import pandas as pd

from . import battery, metrics
from .backtest import PERIODS, WARM_UP, days_of, path_of, read
from .config import BAND, MARKETS, RESULTS
from .conformal import WINDOW, missing, widen
from .features import exogenous
from .gate import Panel
from .models import TRAIN_START

# Written down before the test run: these comparisons and no others get a p-value (Holm-corrected per market).
COMPARISONS = {
    "ready-made model against trained trees": ("chronos3-small/gate", "gbm/gate"),
    "ready-made model against LEAR": ("chronos3-small/gate", "lear/gate"),
    "trees against LEAR": ("gbm/gate", "lear/gate"),
    "inputs against none, ready-made model": ("chronos3-small/gate", "chronos3-small/none"),
    "new version against old": ("chronos3-small/gate", "chronos2/gate"),
    "average of two against trees": ("average-2/gate", "gbm/gate"),
    "average of three against LEAR": ("average-3/gate", "lear/gate"),
    "evening forecast, trees": ("gbm/evening", "gbm/gate"),
    "evening forecast, LEAR": ("lear/evening", "lear/gate"),
    "evening forecast, ready-made model": ("chronos3-small/evening", "chronos3-small/gate"),
}
AVERAGES = {
    "average-2": ["gbm", "chronos3-small"],
    "average-3": ["lear", "gbm", "chronos3-small"],
    "average-local": ["lear", "gbm"],  # what `powerprice tomorrow` uses; added before the test was scored
}


def forecasts(period: str, market: str) -> dict[str, np.ndarray]:
    out, days = {}, days_of(period)
    for path in sorted(path_of(period, market, "x", "y").parent.glob(f"{market}__*.parquet")):
        _, model, info = path.stem.split("__")
        got, q = read(path)
        assert got.equals(days), path
        out[f"{model}/{info}"] = q
    for name, parts in AVERAGES.items():
        for info in ("gate", "evening"):
            if all(f"{p}/{info}" in out for p in parts):
                out[f"{name}/{info}"] = np.mean([out[f"{p}/{info}"] for p in parts], axis=0)
    return out


def scores(q, fixed, y, last_week) -> dict:
    r = {
        "mae": metrics.mae(q, y),
        "rmae": metrics.mae(q, y) / float(np.abs(y - last_week).mean()),
        "crps": metrics.crps(q, y),
        "coverage": metrics.coverage(q, y),
        "width": metrics.width(q),
        "calibration_error": metrics.calibration_error(q, y),
        "crps_fixed": metrics.crps(fixed, y),
        "coverage_fixed": metrics.coverage(fixed, y),
        "width_fixed": metrics.width(fixed),
    }
    return {k: round(v, 4) for k, v in r.items()} | {
        "reliability": [round(v, 4) for v in metrics.reliability(q, y)]
    }


def hard_hours(tables, market: str, days: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Masks of (days, 24). The first two are chosen by the outcome, so they flatter no model equally."""
    price = tables[f"price_{market}"]
    y = price.loc[days].to_numpy()
    usual = price.shift(1).rolling(28).quantile(0.95).mean(axis=1).loc[days].to_numpy()[:, None]
    closed = holidays.country_holidays(market.upper(), years=sorted(set(days.year)))
    residual = exogenous(Panel(tables), market, "gate" if "wind_own_de" in tables else "prices")
    whole = {
        "public holidays": np.array([d.date() in closed for d in days]),
        "weekends": np.asarray(days.day_of_week >= 5),
    }
    if "residual" in residual:
        r = residual["residual"].mean(axis=1)
        whole["dark and still days (top 10% residual load)"] = (
            r.loc[days] >= r.loc[days].quantile(0.9)
        ).to_numpy()
    return {
        "negative prices": y < 0,
        "price spikes (above twice the usual high)": y > 2 * np.maximum(usual, 1),
        **{k: np.repeat(v[:, None], 24, axis=1) for k, v in whole.items()},
        "all hours": np.ones_like(y, dtype=bool),
    }


def drift(tables, market: str, period: str, qs: dict, fixed: dict, y, last_week, days) -> dict:
    """Month by month: error, coverage, and how far the inputs moved away from the first training set."""
    known = pd.date_range(TRAIN_START, PERIODS[period][0] - pd.Timedelta(days=1))
    inputs = {"price": tables[f"price_{market}"].shift(1)}
    inputs["residual load"] = exogenous(Panel(tables), market, "gate")["residual"]
    out = {}
    for month, at in pd.Series(np.arange(len(days)), index=days.to_period("M")).groupby(level=0):
        i = at.to_numpy()
        base = float(np.abs(y[i] - last_week[i]).mean())
        row = {"mean_price": round(float(y[i].mean()), 1), "last_week_mae": round(base, 3)}
        for name in ("lear/gate", "gbm/gate", "chronos3-small/gate", "average-3/gate"):
            if name in qs:
                row[name] = {
                    "mae": round(metrics.mae(qs[name][i], y[i]), 3),
                    "rmae": round(metrics.mae(qs[name][i], y[i]) / base, 4),
                    "coverage": round(metrics.coverage(qs[name][i], y[i]), 4),
                    "coverage_fixed": round(metrics.coverage(fixed[name][i], y[i]), 4),
                }
        row["psi"] = {
            k: round(metrics.psi(t.loc[known].to_numpy().ravel(), t.loc[days[i]].to_numpy().ravel()), 3)
            for k, t in inputs.items()
        }
        out[str(month)] = row
    return out


def evaluate(tables, period: str) -> dict:
    result = {}
    for market in MARKETS:
        all_q = forecasts(period, market)
        if not all_q:
            continue
        price, warm = tables[f"price_{market}"], days_of(period)
        days = warm[WARM_UP:]
        y_warm, y = price.loc[warm].to_numpy(), price.loc[days].to_numpy()
        last_week = price.shift(7).loc[days].to_numpy()
        fixed = {k: widen(q, y_warm)[WARM_UP:] for k, q in all_q.items()}
        qs = {k: q[WARM_UP:] for k, q in all_q.items()}
        daily = {k: metrics.daily_mae(q, y) for k, q in qs.items()}
        best = battery.income(y, y)
        money = {k: battery.income(q[..., metrics.MID], y) for k, q in qs.items()}
        tests, p = {}, {}
        for title, (a, b) in COMPARISONS.items():
            if a in qs and b in qs:
                diff, low, high = metrics.block_interval(daily[a], daily[b])
                p[title] = metrics.diebold_mariano(daily[a], daily[b])
                tests[title] = {
                    "a": a, "b": b, "diff": round(diff, 3), "low": round(low, 3), "high": round(high, 3),
                    "percent": round(100 * diff / daily[b].mean(), 2), "p": round(p[title], 5),
                }  # fmt: skip
        for title, v in metrics.holm(p).items():
            tests[title]["p_holm"] = round(v, 5)
        result[market] = {
            "days": len(days),
            "mean_price": round(float(y.mean()), 2),
            "models": {k: scores(qs[k], fixed[k], y, last_week) for k in qs},
            "tests": tests,
            "hard": {
                name: {"share": round(float(m.mean()), 4)}
                | {k: round(float(np.abs(y - qs[k][..., metrics.MID])[m].mean()), 2) for k in qs if m.any()}
                for name, m in hard_hours(tables, market, days).items()
            },
            "battery": {
                "perfect_eur_per_day": round(float(best.mean()), 2),
                "share_of_perfect": {k: round(float(v.sum() / best.sum()), 4) for k, v in money.items()},
            },
        }
        if period != "crisis":
            result[market]["months"] = drift(tables, market, period, qs, fixed, y, last_week, days)
    if period == "test":
        costs = {
            m: {
                "/".join(p.stem.split("__")[1:]): json.loads(p.read_text())
                for p in sorted(path_of(period, m, "x", "y").parent.glob(f"{m}__*.json"))
            }
            for m in MARKETS
        }
        (RESULTS / "costs.json").write_text(json.dumps(costs, indent=1) + "\n")
        # the correction that `powerprice tomorrow` puts on its band, from the last days of the test
        days = days_of(period)[-WINDOW:]
        q, y = (
            forecasts(period, "de")["average-local/gate"][-WINDOW:],
            tables["price_de"].loc[days].to_numpy(),
        )
        band = {
            "from": f"{days[0]:%Y-%m-%d}",
            "to": f"{days[-1]:%Y-%m-%d}",
            "move": missing(q, y).round(2).tolist(),
        }
        BAND.write_text(json.dumps(band) + "\n")
    (RESULTS / f"{period}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
