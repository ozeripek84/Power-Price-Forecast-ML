# Full tables

Built from `results/*.json` by `powerprice report`. Words and measures are explained in the [README](../README.md).

## Every forecast

| Forecast | DE error | DE CRPS | DE in band | BE error | BE CRPS | BE in band |
| :-- | --: | --: | --: | --: | --: | --: |
| Same hour last week | 42.80 | 35.58 | 75% | 38.98 | 32.21 | 74% |
| LEAR, prices and load only | 23.73 | 19.14 | 71% | 23.43 | 18.91 | 69% |
| LEAR | 17.81 | 14.30 | 71% | 18.38 | 14.84 | 69% |
| Boosted trees, prices and load only | 24.99 | 20.81 | 52% | 23.38 | 19.43 | 52% |
| Boosted trees | 15.78 | 12.99 | 56% | 14.60 | 12.08 | 59% |
| Chronos-3 small, prices only | 21.28 | 16.95 | 80% | 19.90 | 15.91 | 80% |
| Chronos-3 small | **13.41** | **10.57** | 78% | **13.11** | **10.41** | 78% |
| Chronos-3 mini, prices only | 21.56 | 17.29 | 82% | 20.23 | 16.23 | 82% |
| Chronos-3 mini | 13.85 | 11.00 | 78% | 13.34 | 10.64 | 79% |
| Chronos-2, prices only | 22.45 | 17.91 | 73% | 20.52 | 16.40 | 75% |
| Chronos-2 | 14.64 | 11.64 | 75% | 14.14 | 11.34 | 74% |
| Mean of LEAR and trees | 15.24 | 12.23 | 71% | 15.13 | 12.22 | 71% |
| Mean of trees and Chronos-3 | 13.77 | 10.98 | 71% | 13.13 | 10.53 | 72% |
| Mean of LEAR, trees and Chronos-3 | 14.02 | 11.13 | 76% | 13.86 | 11.07 | 76% |

## Tests, Belgium

| Comparison | Difference | 95% interval | p (Holm) | Verdict |
| :-- | --: | --: | --: | --: |
| Ready-made model against trained trees | -1.49 | -2.12 to -0.93 | < 0.001 | better |
| Ready-made model against LEAR | -5.27 | -6.85 to -3.90 | < 0.001 | better |
| Trees against LEAR | -3.77 | -5.15 to -2.54 | < 0.001 | better |
| Inputs against none, ready-made model | -6.79 | -8.05 to -5.65 | < 0.001 | better |
| New version against old | -1.03 | -1.44 to -0.69 | < 0.001 | better |
| Average of two against trees | -1.47 | -1.81 to -1.15 | < 0.001 | better |
| Average of three against LEAR | -4.52 | -5.67 to -3.48 | < 0.001 | better |
| Evening forecast, trees | +0.13 | +0.00 to +0.25 | 0.102 | no clear difference |
| Evening forecast, LEAR | +0.05 | -0.01 to +0.13 | 0.131 | no clear difference |
| Evening forecast, ready-made model | +0.12 | +0.01 to +0.22 | 0.102 | no clear difference |

## Hard hours, Belgium

| Hours | Share | Same hour last week | LEAR | Boosted trees | Chronos-3 small | Mean of LEAR, trees and Chronos-3 |
| :-- | --: | --: | --: | --: | --: | --: |
| Negative prices | 3.1% | 58.8 | 27.6 | 25.5 | 24.5 | **22.9** |
| Price spikes (above twice the usual high) | 0.3% | 260.0 | **209.9** | 267.5 | 212.7 | 230.0 |
| Public holidays | 3.5% | 54.9 | 23.9 | 20.3 | 19.1 | **19.0** |
| Weekends | 28.9% | 38.2 | 18.3 | 13.0 | **11.9** | 12.8 |
| Dark and still days (top 10% residual load) | 10.1% | 33.0 | 15.4 | 12.9 | **11.5** | 11.7 |
| All hours | 100.0% | 39.0 | 18.4 | 14.6 | **13.1** | 13.9 |

## Month by month, Germany

| Month | Mean price | Last week's price | Mean of three | Ratio | In band | Shift of prices | Shift of residual load |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| 2025-11 | 102 | 32.7 | 11.6 | 0.35 | 78% | 0.84 | 0.23 |
| 2025-12 | 94 | 27.6 | 9.2 | 0.33 | 83% | 1.00 | 0.38 |
| 2026-01 | 110 | 27.4 | 11.1 | 0.41 | 79% | 0.45 | 0.09 |
| 2026-02 | 97 | 21.1 | 8.3 | 0.39 | 82% | 0.55 | 0.24 |
| 2026-03 | 99 | 44.8 | 13.6 | 0.30 | 74% | 0.21 | 0.03 |
| 2026-04 | 78 | 48.5 | 14.2 | 0.29 | 84% | 0.26 | 0.07 |
| 2026-05 | 98 | 34.9 | 13.0 | 0.37 | 87% | 0.55 | 0.20 |
| 2026-06 | 110 | 38.1 | 16.2 | 0.43 | 80% | 0.31 | 0.21 |
| 2026-07 | 105 | 36.5 | 12.5 | 0.34 | 81% | 0.71 | 0.27 |
| 2026-08 | 127 | 31.3 | 13.0 | 0.41 | 81% | 1.52 | 0.47 |
| 2026-09 | 145 | 61.6 | 20.7 | 0.34 | 77% | 1.60 | 0.19 |
| 2026-10 | 170 | 76.2 | 19.4 | 0.26 | 81% | 1.93 | 0.04 |
| 2026-11 | 237 | 75.0 | 19.3 | 0.26 | 85% | 5.54 | 0.28 |

*"Ratio" is the error of the mean of three as a share of the error of last week's price. "Shift" is the population stability index against the days before the test; above 0.25 is usually called a clear shift. "In band" is after the correction.*

## Month by month, Belgium

| Month | Mean price | Last week's price | Mean of three | Ratio | In band | Shift of prices | Shift of residual load |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| 2025-11 | 86 | 25.3 | 8.8 | 0.35 | 81% | 0.95 | 0.25 |
| 2025-12 | 85 | 20.6 | 6.7 | 0.32 | 79% | 1.14 | 0.13 |
| 2026-01 | 108 | 21.4 | 9.1 | 0.43 | 83% | 1.23 | 0.56 |
| 2026-02 | 85 | 19.1 | 6.8 | 0.36 | 81% | 0.91 | 0.86 |
| 2026-03 | 93 | 41.0 | 12.9 | 0.31 | 72% | 0.16 | 0.05 |
| 2026-04 | 79 | 44.4 | 14.6 | 0.33 | 83% | 0.19 | 0.13 |
| 2026-05 | 92 | 35.2 | 11.5 | 0.33 | 89% | 0.45 | 0.75 |
| 2026-06 | 112 | 42.5 | 21.5 | 0.51 | 74% | 0.42 | 0.55 |
| 2026-07 | 109 | 34.9 | 15.0 | 0.43 | 81% | 1.10 | 0.53 |
| 2026-08 | 129 | 30.3 | 14.0 | 0.46 | 84% | 1.81 | 0.43 |
| 2026-09 | 156 | 51.1 | 20.0 | 0.39 | 76% | 2.08 | 0.20 |
| 2026-10 | 174 | 71.0 | 20.2 | 0.28 | 79% | 2.15 | 0.04 |
| 2026-11 | 233 | 69.2 | 18.8 | 0.27 | 86% | 5.32 | 0.77 |

## The validation months

March to October 2025. Every setting was chosen on these months, so the numbers flatter the trained models a little and are not a result.

| Forecast | DE error | DE CRPS | DE in band | BE error | BE CRPS | BE in band |
| :-- | --: | --: | --: | --: | --: | --: |
| Same hour last week | 30.15 | 25.39 | 77% | 28.01 | 23.28 | 77% |
| LEAR, prices and load only | 17.40 | 14.09 | 76% | 16.34 | 13.12 | 76% |
| LEAR | 13.57 | 10.92 | 77% | 13.24 | 10.63 | 77% |
| Boosted trees, prices and load only | 18.29 | 15.22 | 56% | 17.07 | 14.15 | 55% |
| Boosted trees | 11.88 | 9.73 | 57% | 11.38 | 9.41 | 59% |
| Chronos-3 small, prices only | 16.04 | 12.79 | 83% | 15.03 | 11.94 | 84% |
| Chronos-3 small | 10.99 | 8.65 | 81% | 11.07 | 8.78 | 80% |
| Chronos-3 mini, prices only | 16.32 | 13.05 | 86% | 15.41 | 12.24 | 86% |
| Chronos-3 mini | 11.36 | 9.01 | 82% | 11.44 | 9.05 | 80% |
| Chronos-2, prices only | 17.10 | 13.76 | 77% | 15.91 | 12.66 | 77% |
| Chronos-2 | 12.08 | 9.56 | 77% | 11.92 | 9.49 | 75% |
| Mean of LEAR and trees | 11.72 | 9.41 | 74% | 11.40 | 9.20 | 73% |
| Mean of trees and Chronos-3 | **10.80** | **8.60** | 74% | **10.69** | **8.59** | 74% |
| Mean of LEAR, trees and Chronos-3 | 11.05 | 8.78 | 78% | 10.94 | 8.76 | 78% |
