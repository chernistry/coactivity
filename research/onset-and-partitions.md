# Daily feedback and small communities

These opt-in Python APIs are under evaluation. Existing estimators, CLI defaults and saved models are unchanged. All group numbers have meaning only within a single returned mapping. The methods cannot establish a shared cause, identity or intent.

## Daily use

Start with probabilities from a fixed upstream forecaster, available before outcomes. Keep columns aligned to the same ordered sites. Yesterday's state is 0 after a confirmed absence, a positive integer during an episode and −1 when unknown. Use NaN for missing forecasts and unresolved targets. Always close an issued day before issuing the next one.

```python
from datetime import date
import numpy as np
from coactivity.calibration import OnsetFeedback

day = date(2025, 1, 1)
state = OnsetFeedback.start(3)
forecast, pending = state.issue(day, [.02, .25, np.nan], [0, 2, -1])
saved = pending.dumps()
pending = OnsetFeedback.loads(saved)
np.testing.assert_equal(pending.forecast(day), forecast)
state = pending.advance(day, [0, 1, np.nan], [True, True, False])
saved = state.dumps()
```

Store the authoritative checkpoint atomically. For a missing calendar day, issue and close with empty forecasts, NaN outcomes and all-false observation flags, one entry per site. Keep site order and cutoff in application metadata. The versioned JSON validates the state shape but cannot verify its origin, panel identity or observation vintage.

The first stage adjusts the pooled log odds with a 180-day response. The second redistributes probability between starts and repeats using repeat errors on a 365-day scale. The new stage changes only interior onset probabilities by adding a bounded multiple of their Bernoulli variance. Its feedback combines five eighths of the total residual and three eighths of the onset residual. It has a persistent term and a 30-day decaying term. Each stage learns only after forecasts have been issued for the whole day. The caller must enforce availability at the forecast cutoff and supply comparable series.

## Weather evidence

The benchmark used a specific upstream ridge-logistic model trained separately for starts and repeats. A caller using another forecast must evaluate the combination independently. The upstream model uses 34 fixed features and a one-year local history with 64 context days. The training period was 1952–1978. The prospective comparison used 1981–2025 in Australia, Canada, France plus Spain, and Russia. Each site-year required at least 270 complete days in the preceding year. The target was precipitation of at least 10 mm together with a daily maximum temperature of at least 20 °C, or 25 °C in Australia.

The primary score takes each year's absolute difference between expected and observed counts per 10,000 scored site-days. First average years, then give each region equal weight. Across 1,669,593 complete forecasts, 1,637,826 were onset opportunities. Intervals are paired percentile estimates from 10,000 draws of two-year circular blocks, keeping years aligned across the four regions. The intervals condition on these sites, models and historical data.

| Endpoint | 0.7.0 | Previous research | New feedback | Change vs previous, 95% interval |
|---|---:|---:|---:|---:|
| Starts | 21.952 | 12.487 | 6.948 | −5.539 [−6.809, −4.453] |
| All | 23.247 | 11.955 | 6.477 | −5.477 [−6.811, −4.300] |
| Repeats | 339.864 | 266.134 | 266.134 | 0 [0, 0] |

Both primary gains remained positive with one-year and five-year blocks. The cumulative absolute error per 10,000 over the whole period fell from 2.271 to 0.505 for starts and 1.872 to 0.324 for all events, averaged across regions. Individual probabilities did not improve everywhere. The largest primary increases in log loss and Brier score were 0.334% and 0.138%. Russia's absolute cumulative error for all events rose from 8.10 to 10.89 events. Supplemental reanalysis panels in India and Turkey improved on annual errors. Turkey's full-period absolute count error increased from 0.66 to 10.21 events. Historical observations can be revised, and weather series are dependent.

The observational source was [ClimateShift-75 v1](https://www.kaggle.com/datasets/aqsaumar/climateshift-75-global-climate-change) from [NOAA GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily). Supplemental data came from [India City Weather Daily v1](https://www.kaggle.com/datasets/adrianmcmahon/india-city-weather-daily-1950-2026) and [Turkish Cities Weather v1](https://www.kaggle.com/datasets/miraelikel/turkish-cities-weather-dataset-2003-2026), based on [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) and reanalysis. Derived indicators use date alignment, station selection, duplicate removal and binary thresholds. The separate replay materials include the source receipts and methodology.

## Small weighted graphs

```python
import networkx as nx
from coactivity.partitions import guarded_partition

graph = nx.disjoint_union(nx.complete_graph(6), nx.complete_graph(18))
nx.set_edge_attributes(graph, 1.0, "weight")
labels = guarded_partition(graph)
assert labels is not None
assert len(set(labels.values())) == 2
```

Use a small, simple, undirected graph with explicit positive finite edge strengths. An absent split is represented by None. The model can discard a weaker mode of edge strengths. It fits spectral proposals, tests the fit against dispersion and triangle closure, and tries local changes to the groups. The implementation retains the accepted starting partition if a refinement fails the triangle check. Each resulting group must be connected on retained support. A disconnected reference class therefore cannot be recovered exactly. Keep insertion order and library versions fixed for reproducibility. Dense spectral calculations take quadratic memory and cubic time.

For four to ten distinct graphs on the same ordered sensors use `from coactivity.partitions import repeated_partition`, then `labels = repeated_partition(graphs)`. This estimator requires independent, equally exposed observations with fixed membership. Missing edges count as observed zeros. Never simulate additional evidence by copying graphs. The method tests for shifts and excess dispersion and can return None. Only eight layers were studied.

## Recovery evidence and limits

On 2,560 new synthetic graphs with unequal groups, the smallest group was recovered exactly in 235 cases against 208 for the previous research method and 114 for the 0.7.0 consensus. The paired gain over the previous method was 1.05 percentage points, with a 95% interval from 0.55 to 1.56. Whole partitions matched in 151 versus 89 cases. Decisions to abstain were unchanged across all 4,928 graphs, with zero offers on 96 primary small-world controls and two offers on 960 other rings. One of 112 order perturbations changed the mapping.

The gain was concentrated in groups of eight nodes. For six nodes, there were only 11 exact matches versus 10 for the previous method. Only 17 of the 1,280 six-node targets were connected even before edge filtering. On six disjoint physical feature panels from [wheat](https://doi.org/10.24432/C5H30K) and [wine](https://doi.org/10.24432/C5PC7J), both guarded versions abstained throughout. The existing consensus returned all six partitions with a mean smallest-group F1 of 0.702, without an exact match. Wheat data had previously appeared in another study. These feature panels give descriptive transfer evidence only.

With eight observations and a stable synthetic partition, the repeated method recovered 81 of 96 six-node targets versus 50 for summed-weight consensus and 72 for the previous research estimator on the same sums. It also returned a partition on two of 48 abrupt-change controls. These trials use eight times the observations of the single-graph trials. On three distinct groups of 36 stations, using eight annual temperature graphs per group, the repeated method abstained on all three. Summed-weight consensus found two of three smallest geographic groups exactly. Geography is only a proxy for weather structure and annual observations can be dependent. Prefer established methods on these real data. There is no evidence of universal improvement.

### Independent follow-up for six-node targets

A separate, fixed-size replication used 512 fresh networks with eight observations each. Exact six-node recovery was 436/512 for repeated observations, 284/512 for 0.7.0 on summed weights, 404/512 for the prior structural estimator on summed weights and 430/512 for the new guarded method on summed weights. The respective paired gains were 29.69, 6.25 and 1.17 percentage points. The last interval crossed zero (−2.15 to 4.30 points), so the test requiring improvement against all three comparators failed. This follow-up cannot establish an improvement on a single observation or on measured weather networks.
