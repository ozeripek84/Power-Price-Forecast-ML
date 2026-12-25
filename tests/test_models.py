import numpy as np
import pandas as pd

from powerprice import models
from powerprice.config import QUANTILES
from powerprice.gate import Panel, hide_the_future
from powerprice.metrics import coverage, mae

DAYS = pd.date_range("2025-01-06", "2025-02-02")
FAST = models.GbmSettings(n_estimators=60, refit_days=28)


def scores(tables, q):
    return mae(q, tables["price_de"].loc[DAYS].to_numpy())


def test_all_models_return_sorted_deciles_and_beat_last_week(tables):
    panel = Panel(tables)
    base = models.naive(panel, "de", DAYS)
    lear = models.lear(panel, "de", "gate", DAYS, models.LearSettings(refit_days=28))
    gbm = models.gbm(panel, "de", "gate", DAYS, FAST)
    for q in (base, lear, gbm):
        assert q.shape == (len(DAYS), 24, len(QUANTILES)) and np.isfinite(q).all()
        assert (np.diff(q, axis=-1) >= 0).all()
    assert scores(tables, lear) < 0.6 * scores(tables, base)
    assert scores(tables, gbm) < 0.7 * scores(tables, base)
    y = tables["price_de"].loc[DAYS].to_numpy()
    assert 0.6 < coverage(lear, y) < 0.95


def test_naive_is_the_same_hour_last_week(tables):
    q = models.naive(Panel(tables), "de", DAYS)
    np.testing.assert_allclose(q[0, :, 4], tables["price_de"].loc[DAYS[0] - pd.Timedelta(days=7)])


def test_a_forecast_does_not_depend_on_anything_after_the_gate(tables):
    """End to end: training included."""
    day = DAYS[:1]
    noisy = hide_the_future(tables, day[0])
    s = models.LearSettings(refit_days=28)
    for f in (
        lambda p: models.naive(p, "de", day),
        lambda p: models.gbm(p, "de", "gate", day, FAST, quantiles=[0.5]),
        lambda p: models.lear(p, "de", "gate", day, s),
    ):
        np.testing.assert_allclose(f(Panel(tables)), f(Panel(noisy)))


def test_scaler_goes_there_and_back():
    x = np.random.default_rng(0).normal(50, 30, (100, 3))
    s = models.Scaler().fit(x)
    np.testing.assert_allclose(s.back(s.there(x)), x)
