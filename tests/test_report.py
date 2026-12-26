"""From stored forecasts to README tables, on the invented market."""

import json

import numpy as np
import pandas as pd
import pytest

from powerprice import backtest, config, conformal, evaluate, report

FIRST, LAST = pd.Timestamp("2024-11-15"), pd.Timestamp("2025-02-10")
REFITS = [("gbm@" + r, "gate") for r in ("never", "monthly", "weekly", "alarm")]


@pytest.fixture(scope="module")
def finished(tables, tmp_path_factory):
    """A results folder in which every run of the plan has left a forecast: the truth plus some noise."""
    tmp_path, monkeypatch = tmp_path_factory.mktemp("results"), pytest.MonkeyPatch()
    for module in (backtest, evaluate, report):
        monkeypatch.setattr(module, "RESULTS", tmp_path)
    monkeypatch.setattr(evaluate, "BAND", tmp_path / "band.json")
    monkeypatch.setitem(backtest.PERIODS, "test", (FIRST, LAST))
    rng, days = np.random.default_rng(0), backtest.days_of("test")
    for market, runs in backtest.MAIN.items():
        y = tables[f"price_{market}"].loc[days].to_numpy()
        for i, (model, info) in enumerate(runs + REFITS):
            middle = y + rng.normal(0, 3 + i, y.shape)
            q = middle[..., None] + (3 + i) * np.array(
                [-1.28, -0.84, -0.52, -0.25, 0, 0.25, 0.52, 0.84, 1.28]
            )
            path = backtest.path_of("test", market, model, info)
            backtest.save(path, q, days)
            path.with_suffix(".json").write_text(
                json.dumps({"seconds": 9.0, "days": 5, "peak_mb": 400, "fits": 3})
            )
    controls = {
        "gbm": "last_week prices gate evening actual_generation shuffled_labels last_weeks_mean "
        "weather_of_another_day price_of_the_day_itself random_hours random_days",
        "chronos3-small": "own_history history_of_southern_norway days_share_a_batch",
    }
    (tmp_path / "controls").mkdir()
    for name, keys in controls.items():
        (tmp_path / "controls" / f"{name}.json").write_text(json.dumps({k: 10.0 for k in keys.split()}))
    result = evaluate.evaluate(tables, "test")
    some = result["de"]["models"]["gbm/gate"]
    stress = {f"{model}/{info}": some for model, info in backtest.STRESS}
    (tmp_path / "crisis.json").write_text(json.dumps({"de": {"mean_price": 235.0, "models": stress}}))
    (tmp_path / "validation.json").write_text(json.dumps(result))
    (tmp_path / "tuning").mkdir()
    (tmp_path / "tuning" / "gbm.json").write_text("[]")
    yield result
    monkeypatch.undo()


def test_scores_match_a_direct_calculation(finished, tables):
    days = pd.date_range(FIRST, LAST)
    _, q = backtest.read(backtest.path_of("test", "de", "gbm", "gate"))
    direct = np.abs(tables["price_de"].loc[days].to_numpy() - q[backtest.WARM_UP :, :, 4]).mean()
    assert finished["de"]["models"]["gbm/gate"]["mae"] == pytest.approx(direct, abs=1e-4)
    assert finished["de"]["hard"]["all hours"]["gbm/gate"] == pytest.approx(direct, abs=0.01)
    assert finished["de"]["days"] == len(days)


def test_every_planned_comparison_is_there_and_only_those(finished):
    assert set(finished["be"]["tests"]) == set(evaluate.COMPARISONS)
    for t in finished["be"]["tests"].values():
        assert t["low"] <= t["diff"] <= t["high"] and t["p_holm"] >= t["p"]


def test_all_tables_can_be_built(finished):
    r = report.results()
    for name, build in report.TABLES.items():
        lines = build(r).splitlines()
        assert len({line.count("|") for line in lines}) == 1 and len(lines) > 2, name


def test_a_changed_number_is_caught(finished, tmp_path, monkeypatch, capsys):
    template, page = tmp_path / "t.md", tmp_path / "README.md"
    template.write_text("Error {{test|de|models|gbm/gate|mae:.2f}}\n\n{{table:main}}\n")
    monkeypatch.setattr(report, "PAGES", {template: page})
    assert report.build()
    assert report.build(check=True)
    page.write_text(page.read_text().replace("Error ", "Error 1", 1))
    assert not report.build(check=True)
    assert "does not match" in capsys.readouterr().out


def test_the_test_period_stays_closed_until_the_settings_are_frozen(tables, tmp_path, monkeypatch):
    monkeypatch.setattr(backtest, "RESULTS", tmp_path)
    monkeypatch.setattr(backtest, "SETTINGS", tmp_path / "settings.json")
    with pytest.raises(SystemExit, match="not frozen"):
        backtest.run(tables, "test", "de", "naive", "none")
    (tmp_path / "settings.json").write_text('{"frozen": true}')
    path = backtest.path_of("test", "de", "naive", "none")
    path.parent.mkdir(parents=True)
    path.touch()
    with pytest.raises(SystemExit, match="looked at once"):
        backtest.run(tables, "test", "de", "naive", "none")


def test_the_split_is_the_one_in_the_plan():
    text = (config.ROOT / "docs" / "ANALYSIS_PLAN.md").read_text()
    for first, last in (config.VALIDATION, config.TEST):
        assert f"{first:%Y-%m-%d} to {last:%Y-%m-%d}" in text


def test_the_live_band_is_moved_by_what_the_last_days_were_missing(finished, tables):
    band = json.loads(evaluate.BAND.read_text())
    assert band["to"] == f"{LAST:%Y-%m-%d}" and len(band["move"]) == 24
    q = evaluate.forecasts("test", "de")["average-local/gate"][-60:]
    y = tables["price_de"].loc[backtest.days_of("test")[-60:]].to_numpy()
    fixed = np.stack([conformal.move(d, np.array(band["move"])) for d in q])
    held = (fixed[..., 0] <= y + 0.01) & (y <= fixed[..., -1] + 0.01)
    assert (held.mean(axis=0) >= 0.8).all()
