# Rare joint events with 1 to 10 years of history

**Question.** The [0.6.0 study](rare-events.md) gave a small network and a
seasonal rate twenty years of earlier outcomes and found no clear difference
between them. A new site rarely has twenty years. With 1, 3, 5 or 10 earlier
years, does the network add anything to a well smoothed rate for the same
place and season?

The rules in the next section were committed before any outcome of the scored
series was read. Results follow them and do not change them.

## Protocol

### Series

[Selection code](../benchmarks/pair_forecast/history_sites.py) ·
[Selection report](history-sites.json)

| Data | Scored series | Outcome of a day |
|---|---|---|
| Weather | 48 [GHCN-Daily](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt) stations, 12 each in the United States, Australia, Europe and Canada | Maximum temperature ≥25 °C and precipitation ≥25 mm, as in 0.6.0 |
| Rivers | 18 pairs of [USGS](https://waterservices.usgs.gov/) gauges, one pair per hydrologic region | Daily mean flow at both gauges at or above each gauge's own 97.5% quantile for 2000–2009 |
| Simulation | 960 streams from eight scenarios | Drawn with a known probability |

A salted hash of each identifier ordered the candidates. Screens used only
location, distance and the share of days with both measurements. No screen
or log line contains an event count. Weather stations are at least 150 km
from every station used by an earlier study here and from each other. The
gauges of a pair have different HUC8 codes and lie at most 150 km apart. River
thresholds use 2000–2009 only, before every scored day. Different codes do not
mean separate rivers: a later USGS NLDI check shows one development pair here
with one gauge downstream of the other (10319900, 10321000).

Development used the 28 stations of earlier studies and 18 other river pairs,
both through 2019, and separate simulation seeds. The two public targets
differ in persistence. High flow often lasts for days. Heavy rain on a warm
day rarely does.

### Forecast times and history

The scored days are 1 January 2020 to 31 December 2025. Each forecast reads
the 64 earlier days and abstains unless 32 of them are resolved, including one
of the last eight. This is the package rule and no method can override it.
Unresolved targets are not scored.

On 1 January of each scored year every method is refitted on the resolved,
supported days of the preceding 1, 3, 5 or 10 calendar years. All methods and
all lengths score the same days. A station year is scored only when the year
before it has at least 180 such days. One more fit on 2000–2019 repeats the
0.6.0 design.

### Methods

[Estimators](../benchmarks/pair_forecast/history_methods.py)

| Name | Model |
|---|---|
| `history` | Smoothed rate of the last 64 days |
| `mixture` | General online default of the package |
| `rare` | Frozen 0.6.0 network |
| `month` | Seasonal rate of 0.6.0, 30 pseudo-days per calendar month at the site rate |
| `kernel` | Gaussian day-of-year weights (standard deviation 15 days) and the same 30 pseudo-days |
| `local` | 0.6.0 network with one adjustment per site and calendar month |
| `season` | Logistic model with annual and half-year harmonics |
| `state` | `season` plus the smoothed rate of the last 64 days and a signal that halves with each day since the last event |
| `pooled_season`, `pooled_state` | The same, shrunk towards a common season of the declared group |
| `season_network`, `state_network`, `pooled_state_network` | The same plus the network's log odds |
| `season_forget`, `state_forget` | The same with exponential weights, half-life four years |

`state` reads exactly the 64 days that the network reads, as two numbers.
Slopes cannot be negative, as in `fit_rare_calibration`. The declared groups
are the four weather regions and the set of all river pairs. Pooled models
read outcomes of the other series in the group, which is extra information.
The effect of pooling is therefore reported as its own comparison.
Constants were fixed on development series and are recorded in each report.

### Comparisons and the choice

The main comparisons add the network at equal history: `local` against
`month`, `season_network` against `season`, `state_network` against `state`
and `pooled_state_network` against `pooled_state`. A gain over a seasonal
rate alone may come from any reading of recent days. It is credited to the
network only if it also appears over `state`. Gains from more years are
credited to the years, since both sides receive them.

The candidates form a ladder from simple to complex: `month`, `season`,
`pooled_season`, `state`, `pooled_state`, `state_network`,
`pooled_state_network`. A more complex method displaces a simpler one when a
99% interval of its mean log-loss difference over the four history lengths
lies below zero on weather or rivers, and no 95% interval of its log-loss or
Brier difference lies above zero on either. The simplest method that nothing
displaces is chosen. The simulation does not vote. Its scenarios draw a
separate season for every stream, so it shows the price of a poorly declared
group.

### Measures

- Log loss leads. Brier score, bias, and expected and observed counts with an exact Poisson interval are reported with it.
- ECE uses the bin edges of 0.6.0 for comparison with that release. A second version uses the low-risk edges 0, .0005, .001, .002, .003, .005, .0075, .01, .015, .02, .03, .05, .1 and 1.
- Calendar months without any event in the available history are scored separately. Their exposure is kept and no method may forecast zero.
- Abstentions, unresolved targets and series years with too little history are counted.
- Intervals resample series within a region and calendar months, 2,000 paired draws. Sensitivity checks use quarters, years, series only, months only and two more seeds.
- The worst series, regions and years are listed for every comparison.
- In the simulation the loss is the excess over the probability that drew the outcome, on every supported day.

### Simulation

[Generator](../benchmarks/pair_forecast/history_sim.py), seeds 970101–970108
with offsets 0, 1000 and 2000, 40 streams each over 26 years. The scenarios
are steady seasonal rates, near-zero rates (.005–.08%), bursts, changes of
level, long gaps with hidden events, two independent processes on a common
weekly clock, and a season of two to five weeks. A frequent-event control
(15–35%) is excluded from averages. Pooled methods treat ten streams at a
time as one group, although every stream has its own season.

## First-round results

[Weather](history-results/weather.json) · [Rivers](history-results/rivers.json) ·
[Selection](history-results/selection.json) · [Simulation](history-results/simulation.json)

The local replay of 0.6.0 reproduced its published training, stress, weather and local-calibration reports and packaged network byte for byte. In the [original local-calibration test](rare-local.json), the network and monthly rate had log losses .060961 and .060792. Their Brier difference was +.000011 with a paired 95% interval [−.000005, +.000026].

Weather contributed 104,439 of 105,216 days, with 539 events (.516%), 736 unresolved targets and 41 history abstentions. Rivers contributed all 39,456 days with 661 events (1.675%). The thin-history screen removed zero days in both datasets. All comparisons within each dataset share their scored dates.

### How much history?

Mean log loss, lower is better. The 20-year fit repeats the fixed 2000–2019 design of 0.6.0 on the new series. The frozen `rare` scores are .029312 (weather) and .051697 (rivers) at every length.

| Data | Years | `month` | `local` | `state` | `pooled_state` |
|---|---:|---:|---:|---:|---:|
| Weather | 1 | .028901 | .028707 | .027668 | .026677 |
| Weather | 3 | .027535 | .027517 | .026125 | .025635 |
| Weather | 5 | .026763 | .026739 | .025821 | .025482 |
| Weather | 10 | .026149 | .026152 | .025376 | .025277 |
| Weather | 20 (fixed) | .025828 | .025821 | .025288 | .025267 |
| Rivers | 1 | .102942 | .076833 | .073590 | .049339 |
| Rivers | 3 | .098087 | .082404 | .059169 | .045344 |
| Rivers | 5 | .083808 | .062843 | .040758 | .041451 |
| Rivers | 10 | .078871 | .055416 | .038938 | .040427 |
| Rivers | 20 (fixed) | .074092 | .047529 | .038168 | .039833 |

With one year, `local` always uses its site-wide calibration because each month has fewer than 32 possible rows. `month` retains month-specific rates, so this comparison also changes calibration granularity. The three-year pooled forecast has lower log loss than the 20-year monthly rate in each dataset. On rivers, the frozen network outperformed `month` at every length, while the unpooled `state` overtook `pooled_state` at five and ten years.

### Incremental value of the network

Differences below average the four rolling history lengths. Entries are log-loss differences (method minus reference) with paired 95% intervals.

| Comparison | Weather | Rivers |
|---|---:|---:|
| `local` – `month` | −.000058 [−.000295, +.000127] | −.021553 [−.034126, −.012539] |
| Network added to `season` | −.000066 [−.000256, +.000049] | −.028044 [−.043780, −.016608] |
| Network added to `state` | +.000006 [−.000012, +.000027] | +.000012 [−.000274, +.000380] |
| Network added to `pooled_state` | +.000004 [−.000004, +.000014] | −.000087 [−.000363, +.000164] |

Weather `local` log-loss intervals span zero at each length, and river intervals lie below zero. Adding the network to `state` gives log-loss and Brier intervals spanning zero at all four lengths on both datasets. The one-year river `pooled_state_network` log-loss advantage (−.000301 [−.000681, −.000059]) becomes uncertain when averaged across lengths.

### Pooling, choice and failures

Partial pooling of `season` improves weather (−.000441 [−.000667, −.000227]), especially with short histories. The river estimate is +.000819 [−.002734, +.005814]. Adding recent state to `pooled_season` gives −.000123 [−.000366, +.000063] in weather and −.042983 [−.071713, −.023923] in rivers. Pooling adds other series' outcomes. In weather the kernel also improves on monthly rates (−.000583 [−.000955, −.000254]). Four-year forgetting increases weather log loss by .000097 [.000042, .000147], with an uncertain river difference.

The protocol selects `pooled_state`. Against `month`, mean log-loss differences and 99% intervals are −.001569 [−.002603, −.000762] in weather and −.046787 [−.091254, −.021919] in rivers. Brier differences with 95% intervals are −.000029 [−.000060, −.000006] and −.007347 [−.013328, −.003543]. The pooled model also displaces `state`. Neither network candidate displaces the selected model. Quarter, year, series-only, month-only and both alternate-seed log-loss intervals preserve the pooled gains over `month` and `local`, and include zero for the network additions to `state` and `pooled_state`. River harmonic smoothing alone is sensitive to resampling choice.

Against `month`, nine weather stations worsen, led by SPE00119792 (+.000831). The weakest regional gain is Europe (−.000882), and the weakest year is 2023 (−.000819). All 18 river pairs improve, with the smallest gain for pair 07 (−.005585) and in 2025 (−.014302). Adding the network to `pooled_state` worsens 22 weather stations and seven river pairs. Its worst weather region is the United States (+.000012), and its worst weather and river years are 2024 (+.000028) and 2023 (+.000036).

### Calibration and zero-event history

With one year, `pooled_state` expects 535.21 weather events and 562.93 river events, giving observed/expected ratios 1.007 [.924, 1.096] and 1.174 [1.086, 1.267] (exact Poisson intervals). Its 0.6.0 and low-risk ECEs are .000706/.000835 and .004817/.004187 respectively. At ten years, the monthly weather ECE is lower under both binnings (.000276/.000595 versus .000505/.000648).

Weather has 3,092, 2,745, 2,580 and 2,365 scored series-month cells without events in the respective training histories, followed by 295, 125, 63 and 34 observed events. Rivers have 1,100, 853, 722 and 588 such cells, followed by 471, 254, 121 and 65 events. With one year these cells expose 93,533 weather and 33,483 river days, with mean training exposure 30.22 and 30.46 days. `pooled_state` expects 243.66 and 346.79 events there. At ten years it expects 40.35 and 90.77, respectively. Smoothing preserves positive forecasts despite sparse history.

### Synthetic controls and uncertainty

Across the seven rare scenarios and four lengths, mean excess log loss is .010210 for frozen `rare`, .008939 for `month`, .005401 for `state`, .005386 for `state_network` and .006436 for `pooled_state`. The network adds small gains over `state` in bursts (−.000035 [−.000056, −.000016]) and the independent processes on a shared clock (−.000079 [−.000110, −.000051]). Pooling independently drawn narrow seasons increases loss over `month` by .006089 [.005249, .006932]. In the near-zero scenario with one year and an entirely eventless training history, frozen `rare` predicts 14.32 times the true rate. Gaps leave only 67.35% of histories eligible. The excluded frequent-event control gives frozen `rare` excess loss .340996 and mean probability about 24% of the true mean.

The intervals are pairwise, with fitted forecasts held fixed and possible residual dependence across series and months. Simulation resampling uses streams, even when ten streams share a fit. The selection procedure lacks family-wise error control. Poisson count intervals assume Poisson variation even where floods cluster. The evidence covers the declared series, times and generators. It cannot establish cross-domain generalization or real-time accuracy.
