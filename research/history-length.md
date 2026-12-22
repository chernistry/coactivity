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
gauges of a pair lie in different river basins, at most 150 km apart. River
thresholds use 2000–2009 only, before every scored day.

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
