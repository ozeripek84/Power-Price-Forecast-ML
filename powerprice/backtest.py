"""Run one forecaster over one period and store its forecasts."""

from __future__ import annotations

import dataclasses
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import foundation, models
from .config import CRISIS, QUANTILES, RESULTS, TEST, VALIDATION
from .features import HONEST
from .gate import Panel

PERIODS = {"validation": VALIDATION, "test": TEST, "crisis": CRISIS}
WARM_UP = (
    60  # days forecast before the period, so that error quantiles and conformal bands are ready on day one
)
SETTINGS = RESULTS / "settings.json"
CRISIS_TRAIN_START = pd.Timestamp("2019-01-08")
REFIT = {"never": None, "monthly": 28, "weekly": 7, "daily": 1}

# (model, information) for the main tables
MAIN = {
    "de": [
        ("naive", "none"),
        ("lear", "prices"), ("lear", "gate"), ("lear", "evening"),
        ("gbm", "prices"), ("gbm", "gate"), ("gbm", "evening"),
        ("chronos3-small", "none"), ("chronos3-small", "gate"), ("chronos3-small", "evening"),
        ("chronos3-mini", "none"), ("chronos3-mini", "gate"),
        ("chronos2", "none"), ("chronos2", "gate"), ("chronos2", "evening"),
    ],
}  # fmt: skip
MAIN["be"] = MAIN["de"] + [(m, "evening_both") for m in ("lear", "gbm", "chronos3-small", "chronos2")]
# the retraining rules; "daily" is what was chosen, so gbm/gate stands for it
RULES = [(f"gbm@{rule}", "gate") for rule in ("never", "monthly", "weekly", "alarm")]
# 2022, Germany only: the Belgian load forecast starts in 2024 and there are no own wind and solar forecasts
STRESS = [
    ("naive", "none"), ("lear", "prices"), ("gbm", "prices"),
    ("chronos3-small", "none"), ("chronos3-small", "prices"), ("chronos2", "none"),
]  # fmt: skip


def settings() -> dict:
    """What was chosen on the validation period. The test run refuses to start without it."""
    if SETTINGS.exists():
        return json.loads(SETTINGS.read_text())
    found = {p.name.split(".")[0]: json.loads(p.read_text()) for p in RESULTS.glob("tuning/*.chosen.json")}
    return {"frozen": False} | found


def path_of(period: str, market: str, model: str, info: str) -> Path:
    return RESULTS / "predictions" / period / f"{market}__{model}__{info}.parquet"


def save(path: Path, q: np.ndarray, days: pd.DatetimeIndex) -> None:
    """Quantiles in cents as integers: small files, no loss that matters."""
    path.parent.mkdir(parents=True, exist_ok=True)
    index = pd.MultiIndex.from_product([days, range(24)], names=["day", "hour"])
    cents = np.round(q.reshape(-1, len(QUANTILES)) * 100).astype(np.int32)
    frame = pd.DataFrame(cents, index=index, columns=[f"q{round(p * 100)}" for p in QUANTILES])
    frame.to_parquet(path, compression="zstd")


def read(path: Path) -> tuple[pd.DatetimeIndex, np.ndarray]:
    df = pd.read_parquet(path)
    return pd.DatetimeIndex(df.index.unique("day")), df.to_numpy().reshape(-1, 24, len(QUANTILES)) / 100


def days_of(period: str) -> pd.DatetimeIndex:
    first, last = PERIODS[period]
    return pd.date_range(first - pd.Timedelta(days=WARM_UP), last)


def forecast(
    tables: dict,
    market: str,
    model: str,
    info: str,
    days: pd.DatetimeIndex,
    chosen: dict,
    start=models.TRAIN_START,
) -> np.ndarray:
    """One entry point for every model. `model` may carry a refit rule, as in gbm@monthly."""
    model, _, refit = model.partition("@")
    panel = Panel(tables, allow_after_gate=info not in (*HONEST, "none"))
    if model == "naive":
        return models.naive(panel, market, days)
    if model in ("lear", "gbm"):
        kind = models.LearSettings if model == "lear" else models.GbmSettings
        s = kind(**chosen.get(model, {}))
        if refit == "alarm":
            return models.gbm(panel, market, info, days, s, start=start, alarm=chosen["alarm"][market])
        if refit:
            s = dataclasses.replace(s, refit_days=REFIT[refit])
        return getattr(models, model)(panel, market, info, days, s, start=start)
    context_days = foundation.context_days(chosen, model)
    inputs = foundation.make_inputs(panel, market, None if info == "none" else info, days, context_days)
    return foundation.predict(foundation.load_model(model), inputs)


def run(tables: dict, period: str, market: str, model: str, info: str) -> dict:
    path, chosen = path_of(period, market, model, info), settings()
    if period == "test":
        if not chosen["frozen"]:
            raise SystemExit("settings are not frozen yet: the test period stays closed")
        if path.exists():
            raise SystemExit(f"{path.name} exists: the test period is looked at once")
    days, began = days_of(period), time.time()
    start = CRISIS_TRAIN_START if period == "crisis" else models.TRAIN_START
    q = forecast(tables, market, model, info, days, chosen, start)
    save(path, q, days)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)
    cost = {"seconds": round(time.time() - began, 1), "days": len(days), "peak_mb": round(peak)}
    if models.REFITS:
        cost["fits"] = len(models.REFITS)
    path.with_suffix(".json").write_text(json.dumps(cost) + "\n")
    return cost
