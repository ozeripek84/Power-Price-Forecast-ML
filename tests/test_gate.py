"""The rule the whole project stands on: nothing published after noon on D-1 may reach a forecast for D."""

import numpy as np
import pandas as pd
import pytest

from powerprice.features import HONEST, INFO_SETS, daily_rows, hourly_rows
from powerprice.foundation import make_inputs
from powerprice.gate import GateError, Panel, gate, hide_the_future, published_at

DAY = pd.Timestamp("2024-12-10")
HONEST_CASES = [(m, i) for m in INFO_SETS for i in HONEST]


def test_the_gate_is_noon_on_the_day_before():
    assert gate(DAY) == pd.Timestamp("2024-12-09 12:00")


@pytest.mark.parametrize(
    "column", ["price_de", "wind_tso_de", "solar_tso_de", "wind_18h_be", "wind_actual_de", "solar_actual_be"]
)
def test_late_series_are_refused(tables, column):
    with pytest.raises(GateError):
        Panel(tables).take(column)


@pytest.mark.parametrize("column", ["load_fc_de", "wind_own_de", "wind_11h_be", "sun_de_east"])
def test_early_series_are_allowed(tables, column):
    assert Panel(tables).take(column).loc[DAY].equals(tables[column].loc[DAY])


def test_yesterdays_values_open_at_the_right_time(tables):
    panel = Panel(tables)
    panel.take("price_de", 1)  # auctioned two days before delivery of D
    panel.take("wind_tso_de", 1)
    for lag in (1, 2):
        with pytest.raises(GateError):
            panel.take("wind_actual_de", lag)
    panel.take("wind_actual_de", 3)


def test_a_series_without_a_rule_is_an_error():
    with pytest.raises(KeyError):
        published_at("gas_price", DAY)


@pytest.mark.parametrize("info", ["evening", "actual"])
@pytest.mark.parametrize("build", [hourly_rows, daily_rows])
def test_breaking_the_rule_needs_a_declaration(tables, info, build):
    with pytest.raises(GateError):
        build(Panel(tables), "de", info)
    panel = Panel(tables, allow_after_gate=True)
    build(panel, "de", info)
    assert panel.opened  # and it leaves a trace


@pytest.mark.parametrize("market,info", HONEST_CASES)
def test_inputs_do_not_move_when_the_future_is_replaced_by_noise(tables, market, info):
    """The strong test: it would also catch a mistake inside the feature code, not only a wrong column."""
    noisy = hide_the_future(tables, DAY)
    assert not noisy[f"price_{market}"].loc[DAY].equals(tables[f"price_{market}"].loc[DAY])
    for build in (hourly_rows, daily_rows):
        a, b = build(Panel(tables), market, info), build(Panel(noisy), market, info)
        pd.testing.assert_frame_equal(a.loc[[DAY]], b.loc[[DAY]])
    a, b = (make_inputs(Panel(t), market, info, pd.DatetimeIndex([DAY]), 30)[0] for t in (tables, noisy))
    np.testing.assert_array_equal(a["target"], b["target"])
    for part in ("past_covariates", "future_covariates"):
        for k in a[part]:
            np.testing.assert_array_equal(a[part][k], b[part][k])


@pytest.mark.parametrize("build", [hourly_rows, daily_rows])
def test_the_strong_test_can_fail(tables, build):
    """Negative control: with the evening forecasts the same comparison must find a difference."""
    noisy = hide_the_future(tables, DAY)
    a = build(Panel(tables, allow_after_gate=True), "de", "evening")
    b = build(Panel(noisy, allow_after_gate=True), "de", "evening")
    assert not a.loc[[DAY]].equals(b.loc[[DAY]])
