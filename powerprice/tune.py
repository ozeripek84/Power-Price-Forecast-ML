"""Choose settings on the validation period only. Every trial is written down, also the bad ones."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd

from . import foundation, models
from .backtest import SETTINGS, settings
from .config import MARKETS, RESULTS, VALIDATION
from .gate import Panel

DAYS = pd.date_range(*VALIDATION)
TRIALS = RESULTS / "tuning"


def relative_error(tables, market, middle: np.ndarray) -> float:
    """MAE divided by the MAE of last week's price, so both markets count the same."""
    y = tables[f"price_{market}"].loc[DAYS].to_numpy()
    last_week = tables[f"price_{market}"].shift(7).loc[DAYS].to_numpy()
    return float(np.abs(y - middle).mean() / np.abs(y - last_week).mean())


def _write(name: str, trials: list[dict]) -> dict:
    trials = sorted(trials, key=lambda t: t["score"])
    TRIALS.mkdir(parents=True, exist_ok=True)
    (TRIALS / f"{name}.json").write_text(json.dumps(trials, indent=1) + "\n")
    print(name, "best:", trials[0], flush=True)
    return trials[0]


def _score(tables, trial: dict, f) -> dict:
    by_market = {m: round(relative_error(tables, m, f(m)), 4) for m in MARKETS}
    return trial | by_market | {"score": round(float(np.mean(list(by_market.values()))), 4)}


def gbm_candidates(n: int, seed: int = 0) -> list[models.GbmSettings]:
    rng = np.random.default_rng(seed)
    space = dict(
        window=[None, 365, 180], level=[True, False], n_estimators=[150, 300, 600],
        learning_rate=[0.03, 0.05, 0.1],
        num_leaves=[7, 15, 31, 63], min_child_samples=[10, 20, 40, 80], colsample_bytree=[0.4, 0.7, 1.0],
        subsample=[0.6, 0.8, 1.0], reg_lambda=[0.0, 1.0, 10.0],
    )  # fmt: skip
    drawn = [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(n)]
    return [models.GbmSettings(refit_days=28)] + [models.GbmSettings(refit_days=28, **d) for d in drawn]


def tune_gbm(tables, n: int = 40) -> dict:
    from .features import hourly_rows

    rows = {m: hourly_rows(Panel(tables), m, "gate") for m in MARKETS}

    def middle(m, s):
        return models.gbm(Panel(tables), m, "gate", DAYS, s, quantiles=[0.5], rows=rows[m])[..., 0]

    first = [_score(tables, dataclasses.asdict(s), lambda m, s=s: middle(m, s)) for s in gbm_candidates(n)]
    names = [f.name for f in dataclasses.fields(models.GbmSettings)]
    second = []
    # the three best again, refitted more often and with shorter memories: 180 days won at the edge
    for b in sorted(first, key=lambda t: t["score"])[:3]:
        for window in (180, 120, 90):
            for refit in (7, 1):
                s = models.GbmSettings(**({k: b[k] for k in names} | {"refit_days": refit, "window": window}))
                second.append(_score(tables, dataclasses.asdict(s), lambda m, s=s: middle(m, s)))
                print(second[-1], flush=True)
    top = _write("gbm", first + second)
    return {k: top[k] for k in names}


def tune_lear(tables) -> dict:
    trials = []
    for window in (None, 364):
        for refit in (28, 7, 1):
            s = models.LearSettings(refit_days=refit, window=window)
            f = lambda m, s=s: models.lear_points(Panel(tables), m, "gate", DAYS, s).to_numpy()  # noqa: E731
            trials.append(_score(tables, dataclasses.asdict(s), f))
            print(trials[-1], flush=True)
    top = _write("lear", trials)
    return {k: top[k] for k in ("refit_days", "window")}


def tune_foundation(tables, name: str) -> dict:
    pipeline, trials = foundation.load_model(name), []
    for context_days in (28, 60, 120, 340):
        for info in ("gate", None):

            def middle(m, c=context_days, i=info):
                items = foundation.make_inputs(Panel(tables), m, i, DAYS, c)
                return foundation.predict(pipeline, items)[..., 4]

            trials.append(_score(tables, {"context_days": context_days, "info": info or "none"}, middle))
            print(trials[-1], flush=True)
    _write(name, trials)
    best = min((t for t in trials if t["info"] == "gate"), key=lambda t: t["score"])
    # the larger Chronos-3 takes the context chosen with the small one: trying it too would take six hours
    return {"context_days": best["context_days"]}


def tune(tables, name: str) -> None:
    chosen = {"gbm": tune_gbm, "lear": tune_lear}.get(name, lambda t: tune_foundation(t, name))(tables)
    part = TRIALS / f"{name}.chosen.json"
    part.write_text(json.dumps(chosen) + "\n")


def freeze() -> None:
    """Collect the choices in one file. After this commit nothing may change before the test run."""
    if settings()["frozen"]:
        raise SystemExit("already frozen")
    parts = {
        p.name.removesuffix(".chosen.json"): json.loads(p.read_text()) for p in TRIALS.glob("*.chosen.json")
    }
    # the retraining alarm: 10% worse, against last week's price, than on the validation period
    valid = json.loads((RESULTS / "validation.json").read_text())
    parts["alarm"] = {m: round(1.1 * valid[m]["models"]["gbm/gate"]["rmae"], 4) for m in MARKETS}
    SETTINGS.write_text(json.dumps({"frozen": True} | dict(sorted(parts.items())), indent=1) + "\n")
