"""A small version of the price model that runs in a browser.

It takes what a person can type: wind, sun and demand of tomorrow as daily means, the price of yesterday and
of the past week, the weekday and the month. It is a small relative of the big model, also LightGBM, trained
on the days before the test period. web/model.js computes exactly what this file computes.
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import ROOT, TEST
from .features import calendar, exogenous
from .gate import Panel
from .models import TRAIN_START

FILE = ROOT / "web" / "model.json"
LEVELS = (0.1, 0.5, 0.9)
FEATURES = ["hour", "wind", "solar", "load", "price_yesterday", "price_week", "weekday", "holiday", "month"]
# more wind or sun never raises the price, more demand never lowers it
DIRECTION = [0, -1, -1, 1, 0, 0, 0, 0, 0]
PARAMS = dict(
    n_estimators=150, learning_rate=0.1, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
    monotone_constraints=DIRECTION, verbose=-1, n_jobs=4, random_state=0,
)  # fmt: skip


def smooth_pinball(level: float, width: float = 5.0):
    """Quantile loss with a rounded corner.

    LightGBM refuses direction rules together with its own quantile loss; with this one they hold.
    """

    def gradient(y, f):
        r = y - f
        w = np.where(r > 0, level, 1 - level)
        return -w * np.clip(r / width, -1, 1), w / np.maximum(np.abs(r), width)

    return gradient


def table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per hour. Wind, sun and demand in GW, prices in EUR/MWh."""
    panel = Panel(tables)
    inputs = exogenous(panel, "de", "gate")
    days = tables["price_de"].index
    cal = calendar(days, "de")
    daily = pd.DataFrame(
        {
            "wind": inputs["wind"].mean(axis=1) / 1000,
            "solar": inputs["solar"].mean(axis=1) / 1000,
            "load": inputs["load"].mean(axis=1) / 1000,
            "price_yesterday": panel.take("price_de", 1).mean(axis=1),
            "price_week": sum(panel.take("price_de", k).mean(axis=1) for k in range(1, 8)) / 7,
            "weekday": cal["weekday"],
            "holiday": cal["holiday"],
            "month": days.month,
        }
    )
    index = pd.MultiIndex.from_product([days, range(24)], names=["day", "hour_"])
    out = pd.DataFrame(np.repeat(daily.to_numpy(float), 24, axis=0), index=index, columns=daily.columns)
    out.insert(0, "hour", np.tile(np.arange(24.0), len(days)))
    return out[FEATURES]


def _flat(node: dict, out: list) -> int:
    """A tree as a list of [feature, threshold, left, right] or [value]; returns the position of the node."""
    at = len(out)
    out.append(None)
    if "leaf_value" in node:
        out[at] = [round(node["leaf_value"], 4)]
    else:
        left = _flat(node["left_child"], out)
        right = _flat(node["right_child"], out)
        out[at] = [node["split_feature"], node["threshold"], left, right]
    return at


def fit(x: pd.DataFrame, y: np.ndarray) -> list[lgb.Booster]:
    """One booster per level, learning the distance from last week's mean price."""
    distance = y - x["price_week"].to_numpy()
    return [
        lgb.LGBMRegressor(objective=smooth_pinball(level), **PARAMS).fit(x, distance).booster_
        for level in LEVELS
    ]


def band_correction(x: pd.DataFrame, y: np.ndarray, folds: int = 5, level: float = 0.8) -> float:
    """EUR/MWh to add at both ends of the band, from months the model did not train on (split conformal)."""
    fold = np.arange(len(y)) * folds // len(y)  # whole stretches of time, not random hours
    missing = np.empty(len(y))
    for k in range(folds):
        at = fold == k
        low, _, high = (
            np.sort([b.predict(x[at]) for b in fit(x[~at], y[~at])], axis=0) + x["price_week"].to_numpy()[at]
        )
        missing[at] = np.maximum(low - y[at], y[at] - high)
    return round(float(np.quantile(missing, level)), 1)


BEFORE_TEST = TEST[0] - pd.Timedelta(days=1)


def train(tables: dict[str, pd.DataFrame], first=TRAIN_START, last=BEFORE_TEST) -> dict:
    """The model as a plain dictionary, trained on the days from first to last."""
    days = pd.date_range(first, last)
    x = table(tables).loc[(days, slice(None)), :]
    y = tables["price_de"].loc[days].to_numpy().ravel()
    trees = {}
    for level, booster in zip(LEVELS, fit(x, y), strict=True):
        trees[str(level)] = []
        for t in booster.dump_model()["tree_info"]:
            nodes: list = []
            _flat(t["tree_structure"], nodes)
            trees[str(level)].append(nodes)
    return {
        "about": "German day-ahead price by hour, EUR/MWh. Trained on "
        f"{days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}. A demonstration, not financial advice.",
        "features": FEATURES,
        "limits": {  # smallest, middle and largest value seen in training
            c: [round(float(v), 1) for v in (x[c].min(), x[c].median(), x[c].max())]
            for c in ("wind", "solar", "load", "price_yesterday", "price_week")
        },
        "widen": band_correction(x, y),
        "trees": trees,
    }


def score(tables: dict[str, pd.DataFrame], model: dict, days: pd.DatetimeIndex) -> dict:
    """How good the small model is on days it has not seen. Same two numbers as in the main table."""
    x = table(tables)
    rows = x.xs(0, level=1).loc[days]
    q = np.array([predict(model, r) for r in rows.to_dict("records")])
    y = tables["price_de"].loc[days].to_numpy()
    inside = (y >= q[..., 0]) & (y <= q[..., 2])
    return {"mae": round(float(np.abs(y - q[..., 1]).mean()), 2), "coverage": round(float(inside.mean()), 3)}


def write(model: dict) -> None:
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(model, separators=(",", ":")) + "\n")


def _walk(nodes: list, row: np.ndarray) -> float:
    n = nodes[0]
    while len(n) > 1:
        n = nodes[n[2] if row[n[0]] <= n[1] else n[3]]
    return n[0]


def predict(model: dict, day: dict[str, float]) -> list[list[float]]:
    """24 rows of [low, middle, high] for one day, in plain Python. web/model.js does the same."""
    out = []
    for hour in range(24):
        row = [float(hour if f == "hour" else day[f]) for f in model["features"]]
        q = sorted(day["price_week"] + sum(_walk(t, row) for t in trees) for trees in model["trees"].values())
        out.append([q[0] - model["widen"], q[1], q[2] + model["widen"]])
    return out


def load() -> dict:
    return json.loads(FILE.read_text())
