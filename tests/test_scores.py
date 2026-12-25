import numpy as np
import pytest

from powerprice import battery, metrics
from powerprice.config import QUANTILES
from powerprice.conformal import widen

RNG = np.random.default_rng(0)


def test_pinball_of_the_median_alone_is_the_absolute_error():
    y = RNG.normal(0, 1, (5, 24))
    q = np.zeros((5, 24, 9))
    assert metrics.crps(q, y) == pytest.approx(np.abs(y).mean())  # all deciles equal: CRPS is the MAE


def test_true_quantiles_are_calibrated_and_score_best():
    from scipy.stats import norm

    y = RNG.normal(0, 1, (400, 24))
    true = np.broadcast_to(norm.ppf(QUANTILES), (400, 24, 9))
    assert metrics.coverage(true, y) == pytest.approx(0.8, abs=0.02)
    assert metrics.calibration_error(true, y) < 0.01
    assert metrics.crps(true, y) < metrics.crps(true * 0.4, y)
    assert metrics.crps(true, y) < metrics.crps(true * 2.5, y)


def test_diebold_mariano_sees_a_difference_only_when_there_is_one():
    a, b = RNG.gamma(2, 1, 300), RNG.gamma(2, 1, 300)
    assert metrics.diebold_mariano(a, b) > 0.05
    assert metrics.diebold_mariano(a, a + 0.3 + RNG.normal(0, 0.5, 300)) < 0.001
    mean, low, high = metrics.block_interval(a + 1, a)
    assert (mean, low, high) == pytest.approx((1, 1, 1))


def test_holm_never_makes_a_p_value_smaller():
    p = {"a": 0.01, "b": 0.04, "c": 0.03}
    assert metrics.holm(p) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_psi_is_zero_for_the_same_data_and_large_after_a_shift():
    x = RNG.normal(0, 1, 5000)
    assert metrics.psi(x, x) == pytest.approx(0, abs=1e-9)
    assert metrics.psi(x, x + 1.5) > 0.2


@pytest.mark.parametrize("scale", [0.3, 3.0])
def test_conformal_repairs_a_band_that_is_too_narrow_or_too_wide(scale):
    from scipy.stats import norm

    y = RNG.normal(0, 10, (300, 24))
    q = np.broadcast_to(norm.ppf(QUANTILES) * 10 * scale, (300, 24, 9)).copy()
    fixed = widen(q, y)
    assert abs(metrics.coverage(q, y) - 0.8) > 0.15
    assert abs(metrics.coverage(fixed[60:], y[60:]) - 0.8) < 0.03
    assert (np.diff(fixed, axis=-1) >= 0).all()


def test_conformal_does_not_use_the_day_it_corrects():
    y = RNG.normal(0, 10, (100, 24))
    q = np.broadcast_to(np.linspace(-5, 5, 9), (100, 24, 9)).copy()
    changed = y.copy()
    changed[80:] += 1000
    np.testing.assert_array_equal(widen(q, y)[80], widen(q, changed)[80])
    assert not np.array_equal(widen(q, y)[81], widen(q, changed)[81])


def test_battery_buys_low_and_sells_high():
    price = np.array([50.0] * 24)
    price[3:5], price[18:20] = 10, 100
    sale = battery.plan(price)
    assert sale[18:20] == pytest.approx([1, 1])
    assert sale[sale < 0].sum() == pytest.approx(-2 / 0.85)
    assert battery.plan(np.full(24, 50.0)) == pytest.approx(np.zeros(24))  # no spread, no trade


def test_no_forecast_earns_more_than_perfect_foresight():
    actual = RNG.normal(60, 40, (20, 24))
    best = battery.income(actual, actual)
    other = battery.income(actual + RNG.normal(0, 30, actual.shape), actual)
    assert (other <= best + 1e-6).all() and (best >= -1e-9).all()
