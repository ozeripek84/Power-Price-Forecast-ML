# Power-Price-Forecast-ML

An independent portfolio project with public data. It is not a system or the data of any employer, and it is not financial advice.

## Purpose

**The problem.** Whoever sells wind power, runs a factory or owns a battery has to guess tomorrow's 24 electricity prices before noon today. **The data** is public: prices and demand forecasts of the German regulator and the Belgian grid operator, and weather runs. **The method** is a comparison under the bidder's real conditions: simple rules, linear models, boosted trees and ready-made neural networks, all limited to what was public at noon, tested once on later days. **What it is for:** to show a forecast from the raw data to its use, with the mistakes that make such forecasts look better than they are.

## In short

Electricity in Europe is sold a day ahead: at noon the bids for every hour of tomorrow close. A forecast is only useful if it uses what was public **before noon**, yet the grid operators' wind and solar forecasts, a usual input, may by EU rule arrive as late as 18:00. Under a strict noon rule, for Germany and Belgium: does a ready-made time-series model beat models trained on the market itself, and is its band of uncertainty right?

**[Walkthrough notebook](walkthrough.ipynb)**: the project as a lesson, step by step: exploring the data, the noon rule, scaling, a target with spikes, the models from KNN to LightGBM, and the metrics. Run from top to bottom on GitHub Actions. To open it yourself: `uv run --with jupyterlab jupyter lab walkthrough.ipynb`.

**The ready-made model wins, and I had expected the opposite.** Chronos-3 was never trained on this market. It misses the German price by 13.41 EUR/MWh on average, boosted trees by 15.78 and LEAR, the usual yardstick, by 17.81. Belgium gives the same order. It is ahead of the trees in 13 of 13 months in Germany and in 12 of 13 in Belgium. But it needs the same inputs: on prices alone its error is 21.28, worse than both trained models with theirs.

**Its band is nearly right, too.** A band that promises 80% of the hours holds 78% of them; that of the trees only 56%. A simple correction repairs both.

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

395 days, 1 November 2025 to 30 November 2026, forecast once after all settings were frozen ([plan](docs/ANALYSIS_PLAN.md), [settings](results/settings.json)). Error is the mean absolute error of the middle forecast in EUR/MWh; CRPS scores all nine deciles; "in band" is the share of hours between the 10% and the 90% forecast and should be 80%. The mean price was 121 EUR/MWh in Germany and 119 in Belgium.

| Forecast | DE error | DE CRPS | DE in band | BE error | BE CRPS | BE in band |
| :-- | --: | --: | --: | --: | --: | --: |
| Same hour last week | 42.80 | 35.58 | 75% | 38.98 | 32.21 | 74% |
| LEAR | 17.81 | 14.30 | 71% | 18.38 | 14.84 | 69% |
| Boosted trees | 15.78 | 12.99 | 56% | 14.60 | 12.08 | 59% |
| Chronos-3 small, prices only | 21.28 | 16.95 | 80% | 19.90 | 15.91 | 80% |
| Chronos-3 small | **13.41** | **10.57** | 78% | **13.11** | **10.41** | 78% |
| Mean of trees and Chronos-3 | 13.77 | 10.98 | 71% | 13.13 | 10.53 | 72% |
| Mean of LEAR, trees and Chronos-3 | 14.02 | 11.13 | 76% | 13.86 | 11.07 | 76% |

| Comparison | Difference | 95% interval | p (Holm) | Verdict |
| :-- | --: | --: | --: | --: |
| Ready-made model against trained trees | -2.38 | -3.13 to -1.64 | < 0.001 | better |
| Ready-made model against LEAR | -4.40 | -5.63 to -3.22 | < 0.001 | better |
| Trees against LEAR | -2.02 | -3.18 to -0.82 | 0.001 | better |
| Inputs against none, ready-made model | -7.87 | -9.32 to -6.47 | < 0.001 | better |
| New version against old | -1.24 | -1.76 to -0.74 | < 0.001 | better |
| Average of two against trees | -2.01 | -2.44 to -1.61 | < 0.001 | better |
| Average of three against LEAR | -3.79 | -4.68 to -2.93 | < 0.001 | better |
| Evening forecast, trees | -1.58 | -2.03 to -1.13 | < 0.001 | better |
| Evening forecast, LEAR | -0.82 | -1.25 to -0.38 | < 0.001 | better |
| Evening forecast, ready-made model | -1.36 | -1.73 to -1.00 | < 0.001 | better |

*Germany. A minus means that the first one named has the smaller error. Belgium is in the [full tables](docs/RESULTS.md).*

### Is the band right?

| Forecast | DE in band | DE width | BE in band | BE width |
| :-- | --: | --: | --: | --: |
| LEAR | 71.5% → 80.0% | 48 → 59 | 69.2% → 79.1% | 46 → 60 |
| Boosted trees | 55.5% → 80.5% | 33 → 51 | 58.6% → 80.7% | 31 → 48 |
| Chronos-3 small | 77.5% → 81.3% | 40 → 43 | 78.4% → 81.1% | 38 → 41 |
| Mean of LEAR, trees and Chronos-3 | 75.7% → 81.0% | 41 → 46 | 75.9% → 80.7% | 39 → 44 |

*Share of hours in the 10-90% band, before and after a correction that uses only the last 60 days, and the mean width in EUR/MWh.*

![Promised and observed shares](docs/calibration.png)

The trees are far too sure of themselves. The correction brings every band to within two points of the promise, and the price for it is width: the band of the trees grows by more than half, that of Chronos-3 hardly. After it, the ready-made model still has the narrowest band.

### What the evening forecast would add

| What changes | LEAR | Boosted trees | Chronos-3 small |
| :-- | --: | --: | --: |
| Belgium, the 18:00 Belgian forecast instead of the 11:00 one | 18.38 → 18.43 (+0.3%) | 14.60 → 14.73 (+0.9%) | 13.11 → 13.23 (+0.9%) |
| Belgium, the 18:00 forecasts of both countries | 18.38 → 18.19 (-1.0%) | 14.60 → 14.29 (-2.1%) | 13.11 → 12.90 (-1.6%) |
| Germany, the 18:00 forecast instead of my own | 17.81 → 16.98 (-4.6%) | 15.78 → 14.20 (-10.0%) | 13.41 → 12.05 (-10.1%) |

The first row is the clean test: the same operator, the same wind, only later. No model gets better; the differences are not clear in any of the three tests. With the German evening forecast added, Belgium gains one or two percent. The last row mixes two things, the later hour and a better forecast than mine, and Belgium suggests that most of it is the second.

### Hard hours

Germany; the first two rows are chosen by what the price turned out to be.

| Hours | Share | Same hour last week | LEAR | Boosted trees | Chronos-3 small | Mean of LEAR, trees and Chronos-3 |
| :-- | --: | --: | --: | --: | --: | --: |
| Negative prices | 4.9% | 52.4 | 25.2 | 21.0 | 21.1 | **19.5** |
| Price spikes (above twice the usual high) | 0.5% | 232.2 | **136.5** | 202.4 | 146.5 | 160.7 |
| Public holidays | 2.3% | 45.1 | 21.1 | 18.7 | **17.4** | **17.4** |
| Weekends | 28.9% | 40.2 | 17.3 | 13.2 | **11.9** | 12.7 |
| Dark and still days (top 10% residual load) | 10.1% | 44.6 | 20.3 | 21.4 | 17.6 | **17.5** |
| All hours | 100.0% | 42.8 | 17.8 | 15.8 | **13.4** | 14.0 |

Nobody sees a spike coming: even the best forecast is wrong by more than 130 EUR/MWh there. LEAR, the worst of the three on average, is the best in spikes. A straight line can go beyond the prices it has seen, trees cannot.

| 2022, mean price 235 | Error | In band | In band, corrected |
| :-- | --: | --: | --: |
| Same hour last week | 87.1 | 76% | 78% |
| LEAR | 46.5 | 72% | 79% |
| Boosted trees | 44.6 | 49% | 82% |
| Chronos-2, prices only | 38.3 | 73% | 82% |
| Chronos-3 small, prices only | 36.6 | 80% | 82% |
| Chronos-3 small, prices and demand | **36.1** | 77% | 83% |

*Germany in 2022, trained from 2019 on prices and the demand forecast only. The ready-made models may have seen that year in their training, so this table proves nothing for them.*

### What it is worth

A battery of 1 MW and 2 MWh, 85% round trip, plans one cycle a day on the forecast and is paid the real price. Wear, fees and taxes are left out.

| Plan made with | DE EUR/day | DE of ceiling | BE EUR/day | BE of ceiling |
| :-- | --: | --: | --: | --: |
| Same hour last week | 213 | 86.4% | 193 | 85.4% |
| LEAR | 236 | 95.5% | 214 | 94.6% |
| Boosted trees | 234 | 94.7% | 212 | 93.9% |
| Chronos-3 small, prices only | 233 | 94.2% | 212 | 94.0% |
| Chronos-3 small | 239 | **96.7%** | 217 | 96.0% |
| Mean of trees and Chronos-3 | 239 | 96.5% | 217 | 96.0% |
| Mean of LEAR, trees and Chronos-3 | 238 | 96.3% | 217 | **96.2%** |
| Knowing the prices (ceiling) | 247 | 100% | 226 | 100% |

Money forgives more than the error does. Planning with last week's price already earns 86% of the ceiling in Germany, and between the trees and Chronos-3 lie two points. LEAR has a larger error than the trees and earns more: the battery needs the right order of the hours, not the right price.

### Over time, and when to train again

![Error by month](docs/months.png)

| Retrain | DE error | DE trainings | BE error | BE trainings |
| :-- | --: | --: | --: | --: |
| Never | 35.10 | 1 | 37.32 | 1 |
| Every 28 days | 18.73 | 17 | 17.65 | 17 |
| Every 7 days | 17.02 | 65 | 15.97 | 65 |
| Every day (chosen) | **15.78** | 455 | **14.60** | 455 |
| Only when the alarm rings | 18.04 | 30 | 17.60 | 31 |

The mean price in Germany rose from 102 EUR/MWh in the first month of the test to 237 in the last. Trees that are never trained again end not far below the error of last week's price. The alarm watches the error and rings when it grows; with 30 trainings it does better than a fixed plan with 17 and worse than one with 65. Training takes seconds, so training every day is the plain answer.

### Cost

| Forecast | DE seconds per day | BE seconds per day | Peak memory | Weights |
| :-- | --: | --: | --: | --: |
| LEAR | 2.1 | 8.7 | 0.4 GB | trained here |
| Boosted trees | 4.9 | 6.1 | 0.4 GB | trained here |
| Chronos-3 mini | 1.5 | 2.8 | 2.4 GB | 93 MB |
| Chronos-3 small | 9.2 | 16.6 | 3.3 GB | 311 MB |
| Chronos-2 | 0.4 | 0.7 | 1.6 GB | 478 MB |

*GitHub Actions, four processor cores, no graphics card. The machines differ, so read these as sizes, not as a race.*

### Controls

| Control (Germany, validation months) | Error | What to expect |
| :-- | --: | --: |
| Boosted trees as used | 12.04 | the reference |
| Training prices moved to other days | 38.39 | must be as bad as a plain average or worse |
| A plain average: the mean price of last week | 38.60 |  |
| Wind and sun of another day of the month | 18.57 | must fall back towards the next row |
| No wind and sun at all | 18.47 |  |
| Measured wind and sun of the day itself | 11.63 | the gate refuses it; it helps less than the 18:00 forecast (10.88) |
| The price itself as an input | 2.10 | must look absurdly good |
| Test hours drawn at random | 8.88 | how much a careless split flatters |
| Test days drawn at random | 11.19 | the same with whole days |
| Chronos-3 small, prices only | 16.04 | the reference |
| Chronos-3 given the history of southern Norway | 35.67 | must get worse |
| Chronos-3 with many days in one batch | 13.19 | the library default; see below |

Every control did what it should. The two careless splits would have made the trees look better than they are, and the last row would have flattered Chronos-3 by almost a fifth.

## Try it

```bash
uv sync && uv run powerprice download      # prices, demand, wind and sun; no account
uv run powerprice tomorrow                 # tomorrow's German prices with their band; from about 10:00
uv run powerprice serve                    # a small web service, http://127.0.0.1:8000/docs
```

`tomorrow` uses the mean of LEAR and the trees, because it runs without a download of 311 MB. That costs accuracy: 15.24 EUR/MWh in the test against 13.41. [web/](web) holds a small model that runs in a browser; a test holds JavaScript and Python to the same numbers. [Try it here](https://ozeripek84.github.io/live/power-price-forecast/).

One run again, with the settings that were frozen: `uv sync --extra foundation`, then `uv run powerprice backtest validation de gbm gate` and `uv run powerprice evaluate validation`. The heavy runs are in `experiments.yml`. CI turns red when a number on this page is not the measured one, and `quality.yml` trains the trees again and turns red when their error gets too high.

## Decisions, and what did not work

- **Two of my four [expectations](docs/ANALYSIS_PLAN.md) were wrong.** I had written down that the trained models would win, and that a mean of several forecasts would beat each one. The mean was the best on the validation months and lost to Chronos-3 alone in the test. A third was half right: the evening forecast helps in Germany, not clearly in Belgium.
- **The gate is code, not a promise.** Every input has a publication time in [gate.py](powerprice/gate.py), and a forecast that asks for a later one stops. A test puts noise into every value that was not public yet; no forecast may move.
- **An own wind and solar forecast for Germany.** The official one is not public at noon. Mine is trained on the weather run of midnight, and it is weaker: the table on the evening forecast contains that gap for Germany, not for Belgium.
- **Chronos-3 looks at its neighbours.** By default the series of a batch read each other. When the batch holds many days of one market, next Monday tells Friday its price: the error fell from 16.04 to 13.19. I switched it off. Anyone who backtests such a model should check this first.
- **Hours, not quarter-hours.** Since 1 October 2025 the auction clears every 15 minutes. I use the hourly mean that SMARD gives, so that the years stay comparable.
- **The trees were tuned hardest**: 59 settings on the validation months. The ready-made models got four lengths of history to choose from, nothing else.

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
