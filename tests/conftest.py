"""A small invented market with a known rule, so the tests need no download."""

import numpy as np
import pandas as pd
import pytest

from powerprice.config import PLACES


def make_tables(days=260, start="2024-06-01", seed=1):
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=days)
    h = np.arange(24)

    def table(v):
        return pd.DataFrame(v, index=index, columns=range(24))

    weekend = (index.day_of_week >= 5).astype(float)[:, None]
    load = 55 + 8 * np.sin((h - 6) / 24 * 2 * np.pi) - 9 * weekend + rng.normal(0, 1, (days, 1))
    level = np.zeros(days)
    for d in range(1, days):
        level[d] = 0.7 * level[d - 1] + rng.normal(0, 6)
    wind = np.clip(18 + level[:, None] + rng.normal(0, 2, (days, 24)), 0, None)
    solar = np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) * rng.uniform(5, 40, (days, 1))
    price = 2.2 * (load - wind - solar) + 20 + rng.normal(0, 4, (days, 24))
    t = {"price_no2": table(rng.normal(50, 15, (days, 24)))}
    for m in ("de", "be"):
        t[f"price_{m}"] = table(price + rng.normal(0, 1, price.shape))
        t[f"load_fc_{m}"] = table(load * 1000)
        t[f"wind_actual_{m}"], t[f"solar_actual_{m}"] = table(wind * 1000), table(solar * 1000)
    for name in ("wind_own_de", "wind_tso_de", "wind_11h_be", "wind_18h_be"):
        t[name] = table((wind + rng.normal(0, 1, wind.shape)) * 1000)
    for name in ("solar_own_de", "solar_tso_de", "solar_11h_be", "solar_18h_be"):
        t[name] = table(solar * 1000 * rng.normal(1, 0.03, (days, 24)))
    for place, *_ in PLACES:
        t[f"wind_{place}"] = table(6 + level[:, None] / 3 + rng.normal(0, 0.5, (days, 24)))
        t[f"sun_{place}"], t[f"temp_{place}"] = table(solar * 20), table(rng.normal(12, 5, (days, 24)))
    return t


@pytest.fixture(scope="session")
def tables():
    return make_tables()
