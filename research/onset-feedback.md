# Onset correction on station panels not used before

`OnsetFeedback` corrects daily forecasts that an event will start, using the errors of earlier days. Its first
version, called "fast" here, had scales 80 and 10 and a memory of 30 days. The package now holds "slow": 160, 20 and
60 days. Does fast improve on the forecasts before it, on stations that played no part in its design? Should slow
replace it? The second question counts only if the first passes. Both passed, so the decision is to ship slow.

## Data and stations
[ClimateShift-75 v1](https://www.kaggle.com/datasets/aqsaumar/climateshift-75-global-climate-change), built from
[NOAA GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily),
licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Stations were selected, and only their catalogue
details and aggregates are stored here. The study checks the SHA-256 of the archive. An event is a day with at least
10 mm of rain and a maximum of at least 20 °C. A start is an event day whose previous day had no event.

| Panel | Stations | Where | All days scored | Days a start could occur | Starts |
|---|---:|---|---:|---:|---:|
| us_east | 14 | United States, 24-50N, east of 100W | 229,749 | 217,612 | 10,087 |
| us_west | 21 | United States, 24-50N, west of 100W | 325,818 | 321,665 | 3,198 |
| nordic | 20 | Norway, Sweden, Finland, Iceland, Greenland | 286,353 | 285,081 | 1,164 |
| europe | 19 | United Kingdom, Hungary, Romania, Bosnia, Ukraine, Estonia, Lithuania | 294,435 | 290,690 | 3,192 |

A start could occur on a day whose previous day had no event. "Starts" in the tables below means the scores on
those days.

The constants were chosen on six earlier panels (Australia, Canada, France with Spain, Russia, India, Turkey). Those
countries of the station archive were left out here. So was every station that an earlier study had used, and every
station within 25 km of one. Each panel takes all stations that remain (the cap was 32). Two chosen stations lie within
50 km of a used one. [onset-sites.json](onset-sites.json) lists the chosen and excluded stations with the reasons.

## Methods
All methods start from the same upstream probabilities: a local estimator fitted each year on the year before,
combined with the continuation forecast of release 0.7.0 by two logistic models trained on 1952-1978. This upstream
model is part of the benchmark. The package does not ship it. Scored years are 1981-2025. A station takes part in a
year if the year before has 270 complete days. Compared: **0.7.0** (the continuation forecast of that release alone),
**pooled** (upstream, then one odds multiplier for the whole panel), **previous** (pooled, then probability moved
between starts and repeats), **fast** and **slow** (previous, then the onset correction). The stored report and the
scripts call 0.7.0 `release` and previous `conserved`.

## Rules
They were written and locked before any weather value of these stations was read. The annual error is the gap between
expected and observed event counts of one year, per 10,000 station-days, averaged over years and then over panels.
The cumulative error takes the gap over all 45 years at once.

| Rule | Requirement | Step |
|---|---|---|
| a | annual error at least 2% below previous and 0.7.0, with the interval of the difference below zero | 1, 2 |
| d | every panel: log loss and Brier score at most 1% above previous, annual error at most 5% above | 1, 2 |
| e | cumulative error below previous and 0.7.0 | 1, 2 |
| b | annual error of slow at most 5% above fast, by the upper bound | 2 |
| c | the worst panel loss against previous, in log loss and in Brier score, is smaller for slow than for fast | 2 |

Every check had to pass under five bootstrap seeds. Each draws 100,000 samples of two-year blocks of calendar years,
the same years for all panels and methods. All 36 checks of step 1 and all 44 of step 2 passed.

## Results
Lower is better. "Change" is the annual error minus that of previous, with its 95% interval (first seed). Cumulative
errors are means of the four panels.

| Method | Annual, starts | Change | Annual, all | Change | Cumulative, starts | Cumulative, all |
|---|---:|---:|---:|---:|---:|---:|
| 0.7.0 | 29.52 | +12.92 [+10.32, +15.55] | 29.38 | +13.24 [+10.85, +15.66] | 9.28 | 6.42 |
| pooled | 16.58 | -0.02 [-0.10, +0.06] | 16.14 | +0.00 [-0.00, +0.00] | 3.80 | 3.23 |
| previous | 16.60 | | 16.14 | | 3.69 | 3.23 |
| fast | 9.18 | -7.42 [-8.52, -6.33] | 9.04 | -7.11 [-8.15, -6.06] | 0.87 | 0.67 |
| slow | 9.22 | -7.37 [-8.48, -6.28] | 9.05 | -7.09 [-8.11, -6.08] | 0.97 | 0.79 |

Slow does not count better than fast: its point errors are slightly larger, within the 5% of rule b. In europe the
cumulative error for starts went the other way, from 0.61 (previous) to 1.05 (fast) and 1.07 (slow).

## Probability scores by region
Percent change of the score on starts against previous, with 95% intervals. Negative is better.

| Panel | Log loss, fast | Log loss, slow | Brier, fast | Brier, slow |
|---|---|---|---|---|
| us_east | +0.29 [+0.17, +0.40] | +0.15 [+0.06, +0.24] | +0.15 [+0.07, +0.23] | +0.08 [+0.01, +0.14] |
| us_west | -0.05 [-0.18, +0.08] | -0.04 [-0.15, +0.06] | +0.01 [-0.05, +0.06] | -0.00 [-0.04, +0.04] |
| nordic | -0.48 [-0.86, -0.11] | -0.47 [-0.81, -0.15] | -0.08 [-0.21, +0.04] | -0.07 [-0.18, +0.04] |
| europe | -0.05 [-0.23, +0.12] | -0.02 [-0.16, +0.11] | -0.02 [-0.12, +0.06] | -0.01 [-0.09, +0.06] |

**us_east gets worse** with both versions, in log loss and Brier score. Slow halves that loss but does not remove it.

## Limits
- The test is retrospective. All outcomes existed when it ran, and weather records can be revised.
- The constants were chosen on six earlier panels. These four tested that choice and decided between fast and slow, so
  they are now development data.
- Intervals describe variation across years within these stations and this fitted model. They say nothing about other
  stations or a refitted model. Resampling does not rerun the feedback. Another upstream forecaster needs its own test.
- Rule c is easy for any correction that moves less. Only rules a and b test accuracy.
- This repository cannot prove that the rules were locked before the values were read.

## Repeat it
Download version 1 of the dataset as a zip file. From the repository root, this takes a few minutes and writes
`results/public.json`. The stored report is [onset-results/public.json](onset-results/public.json).
```
python benchmarks/onset_feedback/study.py --archive climateshift75.zip --sites research/onset-sites.json --out results
```
