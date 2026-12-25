import numpy as np
import pandas as pd

from powerprice import renewables
from powerprice.gate import hide_the_future


def test_power_curve_starts_saturates_and_cuts_out():
    np.testing.assert_allclose(renewables.power_curve(np.array([0, 3, 12.5, 20, 26])), [0, 0, 1, 1, 0])


def test_own_forecast_follows_the_wind_and_ignores_the_future(tables):
    day = pd.Timestamp("2025-01-15")
    own = renewables.own_forecast(tables, "wind")
    actual = tables["wind_actual_de"]
    late = own.dropna().index[30:]
    assert np.corrcoef(own.loc[late].mean(axis=1), actual.loc[late].mean(axis=1))[0, 1] > 0.8
    hidden = renewables.own_forecast(hide_the_future(tables, day), "wind")
    np.testing.assert_allclose(own.loc[day], hidden.loc[day])


def test_level_correction_uses_settled_days_only():
    days = pd.date_range("2025-01-01", periods=60)
    f = pd.DataFrame(100.0, index=days, columns=range(24))
    a = f * 1.2
    a.iloc[40:] = 9999
    ratio = renewables.level_ratio(f, a, lag=3)
    assert np.isclose(ratio.iloc[42], 1.2) and ratio.iloc[5] == 1 and not np.isclose(ratio.iloc[43], 1.2)
