"""Tomorrow's German prices, from what is public this morning."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data, models, renewables
from .backtest import settings
from .config import BAND, QUANTILES, TZ
from .conformal import move
from .features import exogenous
from .gate import Panel


def tomorrow(refresh: bool = True, day: pd.Timestamp | None = None) -> pd.DataFrame:
    """24 rows with the nine quantiles, from the mean of LEAR and the boosted trees."""
    day = day or pd.Timestamp.now(TZ).tz_localize(None).normalize() + pd.Timedelta(days=1)
    if refresh:
        data.download_market()
    tables = renewables.with_recent_days(data.load(), day)
    panel, days, chosen = Panel(tables), pd.DatetimeIndex([day]), settings()
    needed = {"price of today": panel.take("price_de", 1)} | exogenous(panel, "de", "gate")
    missing = [k for k, t in needed.items() if t.loc[day].isna().any()]
    if missing:
        raise SystemExit(f"not public yet for {day:%Y-%m-%d}: {', '.join(missing)}")
    parts = [
        models.lear(
            panel, "de", "gate", days, models.LearSettings(**chosen.get("lear", {}) | {"refit_days": 28})
        ),
        models.gbm(panel, "de", "gate", days, models.GbmSettings(**chosen.get("gbm", {}))),
    ]
    q = np.mean(parts, axis=0)[0]
    if BAND.exists():
        q = move(q, np.array(json.loads(BAND.read_text())["move"]))
    out = pd.DataFrame(q, columns=[f"q{round(100 * q)}" for q in QUANTILES])
    out.insert(0, "hour", range(24))
    out.insert(0, "day", f"{day:%Y-%m-%d}")
    return out.round(2)
