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
    s = sub.add_parser("report", help="rebuild README and model card from the result files")
    s.add_argument("--check", action="store_true", help="change nothing; exit 1 if a number differs")
    s = sub.add_parser("quality", help="train on the data as downloaded; exit 1 if the error is too high")
    s.add_argument("--ceiling", type=float, required=True, help="error as a share of last week's-price error")
    s = sub.add_parser("tomorrow", help="forecast tomorrow's German prices, hour by hour")
    s.add_argument("--no-refresh", action="store_true", help="use the data that is already on disk")
    sub.add_parser("web-model", help="train the small model that runs in a browser")
    s = sub.add_parser("serve", help="start the web service")
    s.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)

    if a.command == "serve":
        import uvicorn

        uvicorn.run("powerprice.service:app", port=a.port)
        return
    if a.command == "report":
        from . import report

        raise SystemExit(0 if report.build(a.check) else 1)

    from . import backtest, controls, data, evaluate, live, renewables, tune, webmodel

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
    elif a.command == "quality":
        got = controls.quality(data.load())
        print(f"error is {got:.3f} of the error of last week's price; the ceiling is {a.ceiling}")
        raise SystemExit(int(got > a.ceiling))
    elif a.command == "tomorrow":
        print(live.tomorrow(refresh=not a.no_refresh).to_string(index=False))
    elif a.command == "web-model":
        webmodel.write(webmodel.train(data.load()))


if __name__ == "__main__":
    main()
