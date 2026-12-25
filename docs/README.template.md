# Power-Price-Forecast-ML

**Work in progress.** Independent portfolio work with public data. It is not a system or data of any employer, and it is
not financial advice.

Electricity in Europe is sold a day ahead: at noon the bids for all hours of tomorrow close. A forecast is only useful
if it uses what was public before noon, yet many published results use the grid operators' wind and solar forecasts,
which by EU rule may arrive as late as 18:00. This project asks two questions under a strict noon rule, for Germany and
Belgium: does a ready-made time-series model beat models trained on the market itself, and is its uncertainty band
right?

TODO-HEADLINE

```mermaid
flowchart LR
  A[SMARD: prices, load] --> G
  B[Elia: wind and sun, 11:00] --> G
  C[ECMWF weather run, 00:00 UTC] --> O[own wind and solar forecast] --> G
  X[operators' forecast, 18:00] -. refused .-> G
  G{{noon gate}} --> N[same hour last week]
  G --> L[LEAR: 24 LASSO models]
  G --> T[boosted trees, 9 quantiles]
  G --> F[Chronos-3, no training]
  N & L & T & F --> E[error, band, battery value, drift]
```

## Results

{{test|de|days}} test days, 1 November 2025 to 30 November 2026, opened once after all settings were frozen
([plan](docs/ANALYSIS_PLAN.md)). Error is the mean absolute error in EUR/MWh; CRPS scores all nine deciles; "in band" is
the share of hours inside the 10-90% band and should be 80%. The mean price was {{test|de|mean_price:.0f}} EUR/MWh in
Germany and {{test|be|mean_price:.0f}} in Belgium.

{{table:main}}

TODO
