# Analysis plan

Written and committed before any model saw the test period. The git history shows the order.

## Question

Does a ready-made forecasting model, which never saw this market, beat models trained on it? Is its uncertainty band
right? And how much do published results gain from forecasts that arrive after bidding has closed?

## Periods

| Period | Dates | Use |
| :-- | :-- | :-- |
| Training | from 2024-06-08 | grows day by day; always ends the day before the delivery day |
| Validation | 2025-03-01 to 2025-10-31 | every setting and every control |
| Test | 2025-11-01 to 2026-11-30 | run once, after the settings are frozen |
| Crisis | 2022 | a separate stress test, prices and load only, training from 2019 |

Training starts in June 2024 because the archive of weather runs starts in March 2024. The test period starts after the
training data of Chronos-3 ends (2025-01-15) and after the weights of Chronos-2 were published (2025-10-30). The year
2022 may be inside their training data, so the crisis table says so.

## Rules

1. The gate is noon on the day before delivery. Every input has a publication time, and the code refuses later ones.
2. The main measure is the mean absolute error of the middle forecast, in EUR/MWh, per market. The second is the CRPS
   over nine deciles. The band from 10% to 90% should hold 80% of the hours.
3. Ten comparisons get a p-value (`COMPARISONS` in `powerprice/evaluate.py`), from a Diebold-Mariano test on daily
   errors with a one-week Newey-West variance, corrected with Holm's method per market. Intervals come from resampling
   whole weeks. A corrected p-value of 0.05 or more is reported as "no clear difference".
4. Belgium is the clean test of late information: the same operator publishes its forecast at 11:00 and again in the
   evening. In Germany only the evening forecast is public, so there the comparison also contains the quality gap
   between our own forecast and the operators' forecast.
5. If a run fails for a technical reason it may be repeated with the same settings. Nothing else may be repeated.

## Expectations, so that surprises are visible

- The trained trees and LEAR beat the ready-made model when all get the same inputs.
- The ready-made model gains from the inputs but its band stays closer to 80% than the band of the trees.
- The evening forecast helps every model by a few percent.
- The mean of several forecasts beats each of them.
