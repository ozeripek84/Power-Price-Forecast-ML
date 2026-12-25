"""Step 3: a forecasting model that was trained on other people's time series and never sees ours.

It reads the recent price history (and, if allowed, the same forecasts the other models get) and continues it.
Nothing is trained here. torch is imported late, because the rest of the project does not need it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import QUANTILES
from .features import exogenous
from .gate import Panel

# model name: (weights, revision, last date of the data it was trained on)
MODELS = {
    "chronos3-tiny": ("amazon/chronos-3-tiny", "54f1ce6f9b179e4d276c025ba91ccb17c93df235", "2025-01-15"),
    "chronos3-mini": ("amazon/chronos-3-mini", "beab35ff4ac40b6a0c1c814cc2911c87af64cc2f", "2025-01-15"),
    "chronos3-small": ("amazon/chronos-3-small", "970fce788f2d59b637d65c748afc6e6ee580a14c", "2025-01-15"),
    # the data list of its predecessor gives no end date; the weights were published on 2025-10-30
    "chronos2": ("amazon/chronos-2", "95a9710e2596", "2025-10-30"),
}


def make_inputs(
    panel: Panel,
    market: str,
    info: str | None,
    days: pd.DatetimeIndex,
    context_days: int,
    history: str | None = None,
) -> list[dict]:
    """One item per delivery day: prices up to 23:00 on D-1, and known inputs for D if `info` is given."""
    price = panel.take(history or f"price_{market}", 1)  # row D holds the prices of D-1
    future = exogenous(panel, market, info) if info else {}
    items = []
    for day in days:
        back = pd.date_range(day - pd.Timedelta(days=context_days - 1), day)
        item = {"target": price.reindex(back).to_numpy().ravel().astype(np.float32)}
        if future:
            before = back - pd.Timedelta(days=1)
            item["past_covariates"] = {
                k: t.reindex(before).to_numpy().ravel().astype(np.float32) for k, t in future.items()
            }
            item["future_covariates"] = {
                k: t.loc[day].to_numpy().astype(np.float32) for k, t in future.items()
            }
        items.append(item)
    return items


def context_days(chosen: dict, name: str) -> int:
    """The context length is tuned once per family, with the cheapest member."""
    family = "chronos3-mini" if name.startswith("chronos3") else name
    return chosen.get(family, {}).get("context_days", 90)


def load_model(name: str):
    from chronos import BaseChronosPipeline

    repo, revision, _ = MODELS[name]
    return BaseChronosPipeline.from_pretrained(repo, revision=revision, device_map="cpu")


def predict(pipeline, items: list[dict], share_batch: bool = False, batch: int = 64) -> np.ndarray:
    """(days, 24, 9).

    Chronos-3 lets all series of a batch look at each other unless told not to. Here the series of a batch are
    different days of the same market, so the item for next Monday contains the answer for this Friday.
    `share_batch=True` keeps the library default and is only used to measure how much that leaks.
    """
    # keep a target and its inputs together: a group is never split over two batches
    q, _ = pipeline.predict_quantiles(
        items, prediction_length=24, quantile_levels=QUANTILES, batch_size=batch, cross_learning=share_batch
    )
    return np.sort(np.stack([np.asarray(t)[0] for t in q]), axis=-1)
