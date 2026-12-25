"""Dates, markets and places. The split below was committed before any model saw the test period."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
OWN_FORECAST = RESULTS / "own_forecast_de.parquet"
BAND = MODELS / "band_de.json"  # how far the band of `powerprice tomorrow` is moved
TZ = "Europe/Berlin"  # the same clock as Brussels, and the clock of the auction

HISTORY_START = pd.Timestamp("2019-01-01")
WEATHER_START = pd.Timestamp("2024-03-15")  # the archive of ECMWF runs begins on 2024-03-14
VALIDATION = (pd.Timestamp("2025-03-01"), pd.Timestamp("2025-10-31"))  # every setting is chosen here
TEST = (pd.Timestamp("2025-11-01"), pd.Timestamp("2026-11-30"))  # looked at once
CRISIS = (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31"))  # stress period, reported apart

MARKETS = {"de": "Germany-Luxembourg", "be": "Belgium"}
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

# (name, latitude, longitude): where German and Belgian wind and solar farms are concentrated
PLACES = [
    ("de_offshore", 54.4, 6.5),
    ("de_coast", 54.3, 9.0),
    ("de_northwest", 52.8, 8.0),
    ("de_east", 52.4, 13.0),
    ("de_centre", 51.5, 9.0),
    ("de_southeast", 48.7, 12.2),
    ("de_southwest", 48.8, 9.2),
    ("be_offshore", 51.6, 2.9),
    ("be_inland", 50.7, 4.8),
]
