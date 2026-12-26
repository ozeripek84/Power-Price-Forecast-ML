# Model card

**What it is.** Forecasts of the day-ahead electricity price of Germany-Luxembourg and Belgium, hour by hour, with a band. `powerprice tomorrow` is the mean of 24 LASSO models (LEAR) and nine sets of boosted trees; the browser and the web service hold one small set of trees with nine inputs.

**Meant for.** Learning, comparing forecasting methods, and seeing how wind, sun and demand move the price.

**Not meant for.** Trading, bidding, or a contract. It knows nothing about power plant outages, fuel and carbon prices, or flows between countries, and it is not financial advice.

**Data.** SMARD, Elia and ECMWF weather runs, from 8 June 2024. All public; no personal data.

**How good.** Mean absolute error in the test, 1 November 2025 to 30 November 2026, in EUR/MWh:

| | Germany | Belgium |
| :-- | --: | --: |
| Mean of LEAR and trees | {{test|de|models|average-local/gate|mae:.2f}} | {{test|be|models|average-local/gate|mae:.2f}} |
| Same hour last week | {{test|de|models|naive/none|mae:.2f}} | {{test|be|models|naive/none|mae:.2f}} |

**Where it is weak.** In Germany its error is {{test|de|hard|price spikes (above twice the usual high)|average-local/gate:.1f}} EUR/MWh in price spikes and {{test|de|hard|negative prices|average-local/gate:.1f}} in hours with a negative price, against {{test|de|hard|all hours|average-local/gate:.1f}} over all hours. See the table of hard hours in the [README](../README.md).

**The band.** Before the correction the trees hold {{test|de|models|gbm/gate|coverage:.0%}} of the hours in a band that promises 80%. `tomorrow` moves its band by what the last 60 test days were missing; that correction ages, so make it new when you train again.

**When to train again.** See the table of retraining rules in the README. The stored wind and solar models are not refreshed by themselves.

**The small browser model.** Trained up to 31 October 2025 on daily means. Prices have more than doubled since then, and trees that were never trained again were far off by the end of the test (README, "when to train again"). It is there to be played with, not to be believed about today; the big forecasts use 24 values per input. It warns when a value lies outside its training range.
