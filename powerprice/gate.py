"""The gate rule: a forecast for day D may only use what was public at 12:00 on the day before.

Every feature goes through Panel.take(). It knows when each kind of series is published and refuses a value
that a bidder could not have had. Runs that break the rule on purpose must say so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GATE_HOUR = 12

# When the value for delivery day d becomes public: (days after d, hour of the day), Brussels time.
PUBLISHED = [
    # auction results for d come out shortly before 13:00 on d-1, so after the gate for d
    (r"price_", (-1, 13)),
    # Regulation (EU) 543/2013, article 6: day-ahead load forecast two hours before the gate
    (r"load_fc_", (-1, 10)),
    # Elia publishes one forecast at 11:00 and a second one in the evening
    (r".*_11h_", (-1, 11)),
    (r".*_18h_", (-1, 18)),
    # SMARD: the German grid operators send their wind and solar forecasts at 18:00
    (r".*_tso_", (-1, 18)),
    # ECMWF run of 00:00 UTC on d-1 and everything computed from it
    (r"(wind|sun|temp)_(de|be)_", (-1, 11)),
    (r".*_own_", (-1, 11)),
    # measured generation: complete and settled two days later, to be safe
    (r".*_actual_", (2, 0)),
]


class GateError(ValueError):
    """A feature asked for something that was not public at the gate."""


def published_at(column: str, day: pd.Timestamp) -> pd.Timestamp:
    for pattern, (days, hour) in PUBLISHED:
        if re.match(pattern, column):
            return day + pd.Timedelta(days=days, hours=hour)
    raise KeyError(f"no publication rule for {column}")


def gate(day: pd.Timestamp) -> pd.Timestamp:
    return day - pd.Timedelta(days=1) + pd.Timedelta(hours=GATE_HOUR)


@dataclass
class Panel:
    """Days by hours for every series, with the gate in front of it."""

    tables: dict[str, pd.DataFrame]
    allow_after_gate: bool = False
    opened: set[str] = field(default_factory=set)  # which late series a run really used

    def take(self, column: str, lag: int = 0) -> pd.DataFrame:
        """The series as seen for delivery day D, `lag` days back, one row per D."""
        some_day = pd.Timestamp("2026-01-15")
        if published_at(column, some_day - pd.Timedelta(days=lag)) > gate(some_day):
            if not self.allow_after_gate:
                raise GateError(f"{column} for D-{lag} is not public at the gate")
            self.opened.add(column)
        return self.tables[column].shift(lag)

    def target(self, column: str) -> pd.DataFrame:
        """What is to be forecast. Only for training rows and for scoring."""
        return self.tables[column]


def hide_the_future(
    tables: dict[str, pd.DataFrame], day: pd.Timestamp, seed: int = 0
) -> dict[str, pd.DataFrame]:
    """The same tables with noise in every value that was not yet public at the gate for `day`."""
    rng = np.random.default_rng(seed)
    hidden = {}
    for name, t in tables.items():
        late = np.array([published_at(name, d) > gate(day) for d in t.index])
        noise = rng.normal(np.nanmean(t), 10 * np.nanstd(t) + 1, size=t.shape)
        hidden[name] = pd.DataFrame(np.where(late[:, None], noise, t), index=t.index, columns=t.columns)
    return hidden
