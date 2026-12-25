"""The browser model must give the same numbers as Python, and react the way a power market does."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from powerprice import webmodel
from powerprice.config import ROOT

RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def model():
    return webmodel.load()


def random_day(model, stretch=1.0):
    day = {}
    for name, (low, middle, high) in model["limits"].items():
        day[name] = float(RNG.uniform(middle - stretch * (middle - low), middle + stretch * (high - middle)))
    return day | {
        "weekday": int(RNG.integers(7)),
        "holiday": int(RNG.integers(2)),
        "month": int(RNG.integers(1, 13)),
    }


def run_js(script: str, payload) -> list:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    code = f"import * as m from '{(ROOT / 'web' / 'model.js').as_uri()}';import fs from 'fs';{script}"
    r = subprocess.run(
        ["node", "--input-type=module", "-e", code], input=json.dumps(payload), capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_javascript_and_python_agree(model):
    days = [random_day(model, stretch=1.3) for _ in range(200)]
    script = f"""
      const model = JSON.parse(fs.readFileSync({json.dumps(str(webmodel.FILE))}));
      const days = JSON.parse(fs.readFileSync(0));
      console.log(JSON.stringify(days.map((d) => m.predict(model, d))));"""
    ours = np.array([webmodel.predict(model, d) for d in days])
    np.testing.assert_allclose(np.array(run_js(script, days)), ours, atol=1e-9)


def test_values_outside_the_training_range_are_reported(model):
    day = random_day(model) | {"wind": model["limits"]["wind"][2] + 5}
    script = f"""
      const model = JSON.parse(fs.readFileSync({json.dumps(str(webmodel.FILE))}));
      console.log(JSON.stringify(m.outside(model, JSON.parse(fs.readFileSync(0)))));"""
    assert run_js(script, day) == ["wind"]


@pytest.mark.parametrize("name,sign", [("wind", -1), ("solar", -1), ("load", 1)])
def test_more_wind_or_sun_never_raises_the_price_and_more_demand_never_lowers_it(model, name, sign):
    low, _, high = model["limits"][name]
    for _ in range(20):
        day = random_day(model)
        middle = np.array(
            [np.array(webmodel.predict(model, day | {name: v}))[:, 1] for v in np.linspace(low, high, 6)]
        )
        assert (sign * np.diff(middle, axis=0) >= -1e-9).all()


def test_the_band_surrounds_the_middle(model):
    q = np.array([webmodel.predict(model, random_day(model)) for _ in range(50)])
    assert (q[..., 0] <= q[..., 1]).all() and (q[..., 1] <= q[..., 2]).all()
