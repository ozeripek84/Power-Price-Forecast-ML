# Power-Price-Forecast-ML

An independent portfolio project with public data. It is not a system or the data of any employer, and it is not financial advice.

## Purpose

**The problem.** Whoever sells wind power, runs a factory or owns a battery has to guess tomorrow's 24 electricity prices before noon today. **The data** is public: prices and demand forecasts of the German regulator and the Belgian grid operator, and weather runs. **The method** is a comparison under the bidder's real conditions: simple rules, linear models, boosted trees and ready-made neural networks, all limited to what was public at noon, tested once on later days. **What it is for:** to show a forecast from the raw data to its use, with the mistakes that make such forecasts look better than they are.

## In short

Electricity in Europe is sold a day ahead: at noon the bids for every hour of tomorrow close. A forecast is only useful if it uses what was public **before noon**, yet the grid operators' wind and solar forecasts, a usual input, may by EU rule arrive as late as 18:00. Under a strict noon rule, for Germany and Belgium: does a ready-made time-series model beat models trained on the market itself, and is its band of uncertainty right?

**[Walkthrough notebook](walkthrough.ipynb)**: the project as a lesson, step by step: exploring the data, the noon rule, scaling, a target with spikes, the models from KNN to LightGBM, and the metrics. Run from top to bottom on GitHub Actions. To open it yourself: `uv run --with jupyterlab jupyter lab walkthrough.ipynb`.

**The ready-made model wins, and I had expected the opposite.** Chronos-3 was never trained on this market. It misses the German price by {{test|de|models|chronos3-small/gate|mae:.2f}} EUR/MWh on average, boosted trees by {{test|de|models|gbm/gate|mae:.2f}} and LEAR, the usual yardstick, by {{test|de|models|lear/gate|mae:.2f}}. Belgium gives the same order. It is ahead of the trees in {{ahead|de}} of 13 months in Germany and in {{ahead|be}} of 13 in Belgium. But it needs the same inputs: on prices alone its error is {{test|de|models|chronos3-small/none|mae:.2f}}, worse than both trained models with theirs.

**Its band is nearly right, too.** A band that promises 80% of the hours holds {{test|de|models|chronos3-small/gate|coverage:.0%}} of them; that of the trees only {{test|de|models|gbm/gate|coverage:.0%}}. A simple correction repairs both.

**Later information was worth little, a better forecast a lot.** In Belgium the same operator publishes at 11:00 and again in the evening, and the later one brings no clear gain. In Germany the evening forecast lowers the error by up to a tenth, but there it replaces my own, weaker one. A test that uses it shows a result that nobody could have had at noon.

```mermaid
flowchart LR
  A[SMARD: prices, demand forecast] --> G
  B[Elia: Belgian wind and sun, 11:00] --> G
  C[ECMWF weather run of 00:00 UTC] --> O[own wind and solar forecast] --> G
  X[operators' forecast, 18:00] -. refused .-> G
  G[[noon gate]] --> N[same hour last week]
  G --> L[LEAR: 24 LASSO models]
  G --> T[boosted trees, 9 quantiles]
  G --> F[Chronos-3, no training]
  N & L & T & F --> E[error, band, battery value, drift]
```

## Results

{{test|de|days}} days, 1 November 2025 to 30 November 2026, forecast once after all settings were frozen ([plan](docs/ANALYSIS_PLAN.md), [settings](results/settings.json)). Error is the mean absolute error of the middle forecast in EUR/MWh; CRPS scores all nine deciles; "in band" is the share of hours between the 10% and the 90% forecast and should be 80%. The mean price was {{test|de|mean_price:.0f}} EUR/MWh in Germany and {{test|be|mean_price:.0f}} in Belgium.

{{table:main}}

{{table:tests_de}}

*Germany. A minus means that the first one named has the smaller error. Belgium is in the [full tables](docs/RESULTS.md).*

### Is the band right?

{{table:bands}}

*Share of hours in the 10-90% band, before and after a correction that uses only the last 60 days, and the mean width in EUR/MWh.*

![Promised and observed shares](docs/calibration.png)

The trees are far too sure of themselves. The correction brings every band to within two points of the promise, and the price for it is width: the band of the trees grows by more than half, that of Chronos-3 hardly. After it, the ready-made model still has the narrowest band.

### What the evening forecast would add

{{table:evening}}

The first row is the clean test: the same operator, the same wind, only later. No model gets better; the differences are not clear in any of the three tests. With the German evening forecast added, Belgium gains one or two percent. The last row mixes two things, the later hour and a better forecast than mine, and Belgium suggests that most of it is the second.

### Hard hours

Germany; the first two rows are chosen by what the price turned out to be.

{{table:hard_de}}

Nobody sees a spike coming: even the best forecast is wrong by more than 130 EUR/MWh there. LEAR, the worst of the three on average, is the best in spikes. A straight line can go beyond the prices it has seen, trees cannot.

{{table:crisis}}

*Germany in 2022, trained from 2019 on prices and the demand forecast only. The ready-made models may have seen that year in their training, so this table proves nothing for them.*

### What it is worth

A battery of 1 MW and 2 MWh, 85% round trip, plans one cycle a day on the forecast and is paid the real price. Wear, fees and taxes are left out.

{{table:battery}}

Money forgives more than the error does. Planning with last week's price already earns {{test|de|battery|share_of_perfect|naive/none:.0%}} of the ceiling in Germany, and between the trees and Chronos-3 lie two points. LEAR has a larger error than the trees and earns more: the battery needs the right order of the hours, not the right price.

### Over time, and when to train again

![Error by month](docs/months.png)

{{table:refit}}

The mean price in Germany rose from {{test|de|months|2025-11|mean_price:.0f}} EUR/MWh in the first month of the test to {{test|de|months|2026-11|mean_price:.0f}} in the last. Trees that are never trained again end not far below the error of last week's price. The alarm watches the error and rings when it grows; with 30 trainings it does better than a fixed plan with 17 and worse than one with 65. Training takes seconds, so training every day is the plain answer.

### Cost

{{table:costs}}

*GitHub Actions, four processor cores, no graphics card. The machines differ, so read these as sizes, not as a race.*

### Controls

{{table:controls}}

Every control did what it should. The two careless splits would have made the trees look better than they are, and the last row would have flattered Chronos-3 by almost a fifth.

## Try it

```bash
uv sync && uv run powerprice download      # prices, demand, wind and sun; no account
uv run powerprice tomorrow                 # tomorrow's German prices with their band; from about 10:00
uv run powerprice serve                    # a small web service, http://127.0.0.1:8000/docs
```

`tomorrow` uses the mean of LEAR and the trees, because it runs without a download of 311 MB. That costs accuracy: {{test|de|models|average-local/gate|mae:.2f}} EUR/MWh in the test against {{test|de|models|chronos3-small/gate|mae:.2f}}. [web/](web) holds a small model that runs in a browser; a test holds JavaScript and Python to the same numbers. [Try it here](https://ozeripek84.github.io/live/power-price-forecast/).

One run again, with the settings that were frozen: `uv sync --extra foundation`, then `uv run powerprice backtest validation de gbm gate` and `uv run powerprice evaluate validation`. The heavy runs are in `experiments.yml`. CI turns red when a number on this page is not the measured one, and `quality.yml` trains the trees again and turns red when their error gets too high.

## Decisions, and what did not work

- **Two of my four [expectations](docs/ANALYSIS_PLAN.md) were wrong.** I had written down that the trained models would win, and that a mean of several forecasts would beat each one. The mean was the best on the validation months and lost to Chronos-3 alone in the test. A third was half right: the evening forecast helps in Germany, not clearly in Belgium.
- **The gate is code, not a promise.** Every input has a publication time in [gate.py](powerprice/gate.py), and a forecast that asks for a later one stops. A test puts noise into every value that was not public yet; no forecast may move.
- **An own wind and solar forecast for Germany.** The official one is not public at noon. Mine is trained on the weather run of midnight, and it is weaker: the table on the evening forecast contains that gap for Germany, not for Belgium.
- **Chronos-3 looks at its neighbours.** By default the series of a batch read each other. When the batch holds many days of one market, next Monday tells Friday its price: the error fell from {{controls|chronos3-small|own_history:.2f}} to {{controls|chronos3-small|days_share_a_batch:.2f}}. I switched it off. Anyone who backtests such a model should check this first.
- **Hours, not quarter-hours.** Since 1 October 2025 the auction clears every 15 minutes. I use the hourly mean that SMARD gives, so that the years stay comparable.
- **The trees were tuned hardest**: {{trials}} settings on the validation months. The ready-made models got four lengths of history to choose from, nothing else.

## Limits

- Thirteen months are one winter and one summer. The intervals say how sure the differences are within them, not in another market or year.
- Prices more than doubled during the test. That helps a model that reads the latest prices as its input, and hurts trees that learned from older ones. But Chronos-3 was ahead in the first months as well, when the level had hardly moved.
- The archive holds one demand forecast per day. The EU rule wants it two hours before the gate, but allows later updates; the archive does not say whether a value was updated.
- Chronos-3 ends its training data on 15 January 2025, says its publisher, before the test. That cannot be checked from outside.
- The Belgian operator notes gaps between its offshore wind values and the later meter readings for 2018 to 2023. They lie before the data used here.
- The final test has no random forest. In the development months a plain one was level with the tuned LightGBM ([notebook](walkthrough.ipynb), part 7). So "trained models" here means LEAR and LightGBM, and the lead of the ready-made model over a random forest was not measured.
- The battery takes the price as given and has no costs of its own. It ranks forecasts; it is not a business case.

## Data and sources

Prices, demand and German wind and sun: [Bundesnetzagentur | SMARD.de](https://www.smard.de), CC BY 4.0; the regulator says that it is examining the licensing of wholesale prices, so check before you reuse them. Belgian demand, wind and sun: [Elia](https://opendata.elia.be/pages/licence/), CC BY 4.0. Weather: ECMWF runs from the archive of [Open-Meteo](https://open-meteo.com/en/licence), CC BY 4.0. The downloaded data is not in this repository; my forecasts, made from it, are.

Publication times: [Regulation (EU) 543/2013](https://eur-lex.europa.eu/eli/reg/2013/543), articles 6 and 14. LEAR and the way of testing follow [Lago et al.](https://arxiv.org/abs/2008.08004); the band correction is [conformalized quantile regression](https://arxiv.org/abs/1905.03222). [Chronos-3](https://huggingface.co/amazon/chronos-3-small) and [Chronos-2](https://arxiv.org/abs/2510.15821) are by Amazon, Apache-2.0. Earlier comparisons: [Hornek et al.](https://arxiv.org/abs/2506.08113) found older ready-made models on par with classic ones and none better than a seasonal model; [Lipiecki and Weron](https://arxiv.org/abs/2609.00089) found that only one of five families beats trained models everywhere. The code is MIT. Use and limits: [model card](docs/MODEL_CARD.md).
