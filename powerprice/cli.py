"""Command line: download, tune, backtest, evaluate, forecast tomorrow, serve."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="powerprice", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("download", help="fetch prices, load, wind and solar")
    s.add_argument("--weather", action="store_true", help="also fetch every weather run (half an hour)")
    sub.add_parser("own-forecast", help="rebuild our own German wind and solar forecast from the weather")
    s = sub.add_parser("tune", help="choose settings on the validation period")
    s.add_argument("model")
    s = sub.add_parser("controls", help="negative controls on the validation period")
    s.add_argument("model")
    sub.add_parser("freeze", help="write the chosen settings; opens the test period")
    s = sub.add_parser("backtest", help="forecast a whole period with one model")
    s.add_argument("period", choices=["validation", "test", "crisis"])
    s.add_argument("market", choices=["de", "be"])
    s.add_argument("model")
    s.add_argument("info")
    s = sub.add_parser("evaluate", help="scores, tests, hard days, battery and drift of a finished period")
    s.add_argument("period", choices=["validation", "test", "crisis"])
    a = p.parse_args(argv)

    from . import backtest, controls, data, evaluate, renewables, tune

    if a.command == "download":
        data.download_market()
        if a.weather:
            data.download_weather()
    elif a.command == "own-forecast":
        renewables.rebuild()
    elif a.command == "tune":
        tune.tune(data.load(), a.model)
    elif a.command == "controls":
        controls.run(data.load(), a.model)
    elif a.command == "freeze":
        tune.freeze()
    elif a.command == "backtest":
        print(json.dumps(backtest.run(data.load(), a.period, a.market, a.model, a.info)))
    elif a.command == "evaluate":
        evaluate.evaluate(data.load(), a.period)


if __name__ == "__main__":
    main()
