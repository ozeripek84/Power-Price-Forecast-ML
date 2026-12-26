# Power-Price-Forecast-ML

An independent portfolio project with public data. It is not a system or the data of any employer, and it is not
financial advice.

Electricity in Europe is sold a day ahead: at noon the bids for every hour of tomorrow close. A forecast is only useful
if it uses what was public **before noon**, yet the grid operators' wind and solar forecasts, a usual input, may by EU
rule arrive as late as 18:00. Under a strict noon rule, for Germany and Belgium: does a ready-made time-series model
beat models trained on the market itself, and is its band of uncertainty right?

TODO-HEADLINE

```mermaid
flowchart LR
  A[SMARD: prices, demand forecast] --> G
  B[Elia: Belgian wind and sun, 11:00] --> G
  C[ECMWF weather run of 00:00 UTC] --> O[own wind and solar forecast] --> G
  X[operators' forecast, 18:00] -. refused .-> G
  G{{noon gate}} --> N[same hour last week]
  G --> L[LEAR: 24 LASSO models]
  G --> T[boosted trees, 9 quantiles]
  G --> F[Chronos-3, no training]
  N & L & T & F --> E[error, band, battery value, drift]
```

## Results

{{test|de|days}} days, 1 November 2025 to 30 November 2026, forecast once after all settings were frozen
([plan](docs/ANALYSIS_PLAN.md), [settings](results/settings.json)). Error is the mean absolute error of the middle
forecast in EUR/MWh; CRPS scores all nine deciles; "in band" is the share of hours between the 10% and the 90%
forecast and should be 80%. The mean price was {{test|de|mean_price:.0f}} EUR/MWh in Germany and
{{test|be|mean_price:.0f}} in Belgium.

{{table:main}}

{{table:tests_de}}

*Germany. A minus means that the first one named has the smaller error. Belgium is in the
[full tables](docs/RESULTS.md).*

### Is the band right?

{{table:bands}}

*Share of hours in the 10-90% band, before and after a correction that uses only the last 60 days, and the mean width
in EUR/MWh.*

![Promised and observed shares](docs/calibration.png)

TODO-BANDS

### What the evening forecast would add

{{table:evening}}

TODO-EVENING

### Hard hours

Germany; the first two rows are chosen by what the price turned out to be.

{{table:hard_de}}

TODO-HARD

{{table:crisis}}

*Germany in 2022, trained from 2019 on prices and the demand forecast only. The ready-made models may have seen that
year in their training, so this table proves nothing for them.*

### What it is worth

A battery of 1 MW and 2 MWh, 85% round trip, plans one cycle a day on the forecast and is paid the real price. Wear,
fees and taxes are left out.

{{table:battery}}

TODO-BATTERY

### Over time, and when to train again

![Error by month](docs/months.png)

{{table:refit}}

TODO-REFIT

### Cost

{{table:costs}}

*GitHub Actions, four processor cores, no graphics card. The machines differ, so read these as sizes, not as a race.*

### Controls

{{table:controls}}

TODO-CONTROLS

## Try it

```bash
uv sync && uv run powerprice download      # prices, demand, wind and sun; no account
uv run powerprice tomorrow                 # tomorrow's German prices with their band; from about 10:00
uv run powerprice serve                    # a small web service, http://127.0.0.1:8000/docs
```

`tomorrow` uses the mean of LEAR and the trees, which runs without the ready-made model
({{test|de|models|average-local/gate|mae:.2f}} EUR/MWh in the test). [web/](web) holds a small model that runs in a
browser; a test holds JavaScript and Python to the same numbers. [Try it here](https://ozeripek84.github.io/live/power-price-forecast/).

One run again, with the settings that were frozen: `uv sync --extra foundation`, then
`uv run powerprice backtest validation de gbm gate` and `uv run powerprice evaluate validation`. The heavy runs are in
`experiments.yml`. CI turns red when a number on this page is not the measured one, and `quality.yml` trains the trees
again and turns red when their error gets too high.

## Decisions, and what did not work

- **The gate is code, not a promise.** Every input has a publication time in [gate.py](powerprice/gate.py), and a
  forecast that asks for a later one stops. A test puts noise into every value that was not public yet; no forecast may
  move.
- **An own wind and solar forecast for Germany.** The official one is not public at noon. Mine is trained on the weather
  run of midnight, and it is weaker: the table on the evening forecast contains that gap for Germany, not for Belgium.
- **Chronos-3 looks at its neighbours.** By default the series of a batch read each other. When the batch holds many
  days of one market, next Monday tells Friday its price: the error fell from
  {{controls|chronos3-small|own_history:.2f}} to {{controls|chronos3-small|days_share_a_batch:.2f}}. I switched it off.
  Anyone who backtests such a model should check this first.
- **Hours, not quarter-hours.** Since 1 October 2025 the auction clears every 15 minutes. I use the hourly mean that
  SMARD gives, so that the years stay comparable.
- **The trees were tuned hardest**: {{trials}} settings on the validation months. The ready-made models got four
  lengths of history to choose from, nothing else.

## Limits

- Thirteen months are one winter and one summer. The intervals say how sure the differences are within them, not in
  another market or year.
- The archive holds one demand forecast per day. The EU rule wants it two hours before the gate, but allows later
  updates; the archive does not say whether a value was updated.
- Chronos-3 ends its training data on 15 January 2025, says its publisher, before the test. That cannot be checked from
  outside.
- The Belgian operator notes gaps between its offshore wind values and the later meter readings for 2018 to 2023. They
  lie before the data used here.
- The battery takes the price as given and has no costs of its own. It ranks forecasts; it is not a business case.

## Data and sources

Prices, demand and German wind and sun: [Bundesnetzagentur | SMARD.de](https://www.smard.de), CC BY 4.0; the regulator says
that it is examining the licensing of wholesale prices, so check before you reuse them. Belgian demand, wind and sun:
[Elia](https://opendata.elia.be/pages/licence/), CC BY 4.0. Weather: ECMWF runs from the archive of
[Open-Meteo](https://open-meteo.com/en/licence), CC BY 4.0. The downloaded data is not in this repository; my
forecasts, made from it, are.

Publication times: [Regulation (EU) 543/2013](https://eur-lex.europa.eu/eli/reg/2013/543), articles 6 and 14. LEAR and the
way of testing follow [Lago et al.](https://arxiv.org/abs/2008.08004); the band correction is
[conformalized quantile regression](https://arxiv.org/abs/1905.03222).
[Chronos-3](https://huggingface.co/amazon/chronos-3-small) and [Chronos-2](https://arxiv.org/abs/2510.15821) are by Amazon,
Apache-2.0. Earlier comparisons: [Hornek et al.](https://arxiv.org/abs/2506.08113) found older ready-made models on par
with classic ones and none better than a seasonal model; [Lipiecki and Weron](https://arxiv.org/abs/2609.00089) found
that only one of five families beats trained models everywhere. The code is MIT. Use and limits:
[model card](docs/MODEL_CARD.md).
