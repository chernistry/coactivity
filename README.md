# coactivity

[![PyPI version](https://img.shields.io/pypi/v/coactivity)](https://pypi.org/project/coactivity/)
[![PyPI downloads per month](https://img.shields.io/pypi/dm/coactivity?label=PyPI%20downloads)](https://pypistats.org/packages/coactivity)
[![GitHub release asset downloads](https://img.shields.io/github/downloads/chernistry/coactivity/total?label=GitHub%20assets)](https://github.com/chernistry/coactivity/releases)
[GitHub Packages · CLI image](https://github.com/users/chernistry/packages/container/package/coactivity)

![Two synthetic activity traces and a five-node co-activity graph](https://raw.githubusercontent.com/chernistry/coactivity/main/docs/coactivity.svg)

Coactivity finds recurring patterns in event data. Compare timelines, trace
sequences and explore graphs while accounting for shared schedules and
missing observations. A repeated pattern can reflect an ordinary workflow.
Timing and similarity alone cannot identify a cause or establish intent.

## Research

**New in 0.8.0.** The default forecasts do not change. The optional
continuation forecast of 0.7.0 now has a
[second test](https://github.com/chernistry/coactivity/blob/main/research/fresh-rivers.md)
and a second, simpler rule, `rule="simple"`. The forecast covers one case: the
day after a joint event, when the same calendar month one year earlier had at
least 14 usable days and no joint event. A joint event is a day on which both
series have an event. The test used 396 river pairs in 20 countries whose
rivers had no part in the design of either rule. Over all days in months
without a joint event the year before, log loss was 10.2% lower with the
default rule than with the direct two-signal model, and 13.8% lower with the
simple rule, which was added because of this result. Choose the simple rule
only for rare events that are known to persist. In all other cases keep the
default, `rule="peers"`. The simple rule does not check how often events
happen. If its training data hold no day after a joint event, every forecast
that it corrects is 0.5, so check the counts first
([guide](https://github.com/chernistry/coactivity/blob/main/docs/pair-forecast.md#the-simple-rule)).
Both rules still expect fewer events than occur, and neither was shown to beat
the default forecast, `mixture`, on the days it changes. On weather the check
for harm is weak: only 11 pairs of weather stations had enough data for the
test on heat events, and no harm was found in them. On four earlier weather
panels the simple rule made the Brier score 0.6% worse.

An opt-in [daily correction](https://github.com/chernistry/coactivity/blob/main/docs/daily-feedback.md)
learns from the past errors of another forecaster on a panel of comparable
series. With few events it corrects little. On 74 weather stations the annual
count error of event starts was 44% lower than with the first two of its three
steps alone. The constants of the correction were proposed on six other
weather panels, but these stations decided between two sets of them. The third
step changes only forecasts of starts. In one of the four regions log loss and
Brier score of starts got worse, log loss by 0.15%
([study](https://github.com/chernistry/coactivity/blob/main/research/onset-feedback.md)).
The correction was tested behind one forecaster, which the package does not
ship. Test it with yours.

Two new functions for small graphs return no partition when the evidence is
weak. `guarded_partition` takes one graph. `repeated_partition` takes four to
ten independent, equally exposed graphs of the same nodes, not cumulative
windows, and was tested with eight. On six panels from two real specimen
datasets `guarded_partition` returned none
([note](https://github.com/chernistry/coactivity/blob/main/research/small-communities.md)).
The repository holds a summary of these trials, but not their code or raw
results, so the figures cannot be repeated from it. `guarded_partition` can
still split a graph that only links nearby points, for example sensors along a
road, and has no groups. Check any partition of such a graph against another
source. For measured data the consensus method below stays the better choice,
although it always returns a partition, with or without real groups. Some
graphs get other groups from it than in 0.7.0
([changelog](https://github.com/chernistry/coactivity/blob/main/CHANGELOG.md)).

**New in 0.7.0.** The first test of the continuation forecast used 25 river
pairs in the United States. Log loss on the same kind of days was 13.8% lower
than with the direct model, but about 73% of that gain came from 2023.
Without that year it was about 5%, with a 95% interval that includes zero
([details](https://github.com/chernistry/coactivity/blob/main/research/forecast-screen.md)).

For weighted graphs, [consensus partitioning](https://github.com/chernistry/coactivity/blob/main/research/community-selection.md)
raised mean adjusted Rand index from 0.663 to 0.709 on 800 synthetic
graphs. It took about 6.4 times as long and also split random graphs.
Use it for exploration. Defaults are unchanged.
[How we chose the methods](https://github.com/chernistry/coactivity/blob/main/research/method-search.md)

[Joint forecasting](https://github.com/chernistry/coactivity/blob/main/research/README.md) compares online estimates, Chronos-Bolt,
boosted trees and neural networks. Earlier trees overpredicted rare events.
The [rare-event study](https://github.com/chernistry/coactivity/blob/main/research/rare-events.md) tests a small network trained
from scratch. On 17,535 held-out station days, local calibration reduced its
calibration error by 61%. A simple seasonal rate achieved a slightly lower
Brier score. A follow-up compared 1, 3, 5 and 10 years of history.
A direct seasonal model using both signals reduced mean log loss by 13.6%
on 35 new river pairs compared with a model using joint history and shared
seasonality. The smaller weather gain was uncertain at the 99% level.
A [one-year continuation study](https://github.com/chernistry/coactivity/blob/main/research/short-history.md)
found that estimating repeat risk from other sites helped on rivers and
hurt on weather. The online mixture remains the default.
See the [research and limitations](https://github.com/chernistry/coactivity/blob/main/research/README.md).

[Run an offline forecast](https://github.com/chernistry/coactivity/blob/main/docs/pair-forecast.md) from a checkout with
`coactivity forecast --method rare examples/rare.json`. Use this option only
for low-incidence processes. The default online mixture and bundled models
require no training or downloads.

## Try the offline event workflow

Install the base package and run a synthetic example. Analysis and replay
work offline. Use a new output directory for each analysis.

```sh
python -m pip install coactivity==0.8.0
coactivity demo --output service-review
coactivity replay service-review/manifest.json
```

Open `service-review/report.html`. Dispatch precedes the queue in all three
synthetic incidents. Either direction can repeat by chance. Under independent
fair orders two of eight possibilities are unanimous, giving **p = 0.25**.
Compare the [raw rows, graph and evidence](https://github.com/chernistry/coactivity/blob/main/docs/event-walkthrough.md) with a
[response-speed control](https://github.com/chernistry/coactivity/blob/main/docs/latency.md).

Use [the migration guide](https://github.com/chernistry/coactivity/blob/main/docs/event-migration.md) to choose the event or
binned API, [schedule controls](https://github.com/chernistry/coactivity/blob/main/docs/windows.md) to test a fixed set of
windows, or the [retail exercise](https://github.com/chernistry/coactivity/blob/main/docs/discovery-validation.md) to see how
missing observations can fill a review list with false candidates.

Try the [observation coverage audit](https://github.com/chernistry/coactivity/blob/main/docs/coverage.md) without installing
Python. From a checkout, run the Linux amd64 CLI with a fictional input.

```sh
docker run --rm -i --network=none ghcr.io/chernistry/coactivity:0.8.0 coverage - < examples/coverage.json
```

One drill has both events, one rules out a shared event and a third has a
recording gap. The bounds are one to two shared episodes. The PyPI badge
counts monthly package downloads across versions. The GitHub badge counts
all release file downloads, including checksum files. Image pulls have
their own counter on the package page. These counts can include automation.

## Working with your own events

Run `coactivity analyze incidents.csv --output review` for unsorted CSV or
use a JSONL file. Inspect rejected rows and missing clocks before interpreting
the evidence. The report and replay manifest contain the accepted records.
Keep them within the original access boundary.

| Question | Guide |
|---|---|
| Could recording gaps hide a shared episode? | [Bound presence and first-event order](https://github.com/chernistry/coactivity/blob/main/docs/coverage.md) |
| Do repeated exports inflate support? | [Count once per declared incident](https://github.com/chernistry/coactivity/blob/main/docs/order.md#several-exports-of-one-incident) |
| Are shared objects or episodes unusual given their popularity? | [Exact binary margins and candidate blocks](https://github.com/chernistry/coactivity/blob/main/docs/incidence.md) |
| Do repeated groups change across periods? | [Membership stability and role trajectories](https://github.com/chernistry/coactivity/blob/main/docs/evolution.md) |
| Are repeated sequences explained by required workflow stages? | [Slot-constrained motif tests](https://github.com/chernistry/coactivity/blob/main/docs/motifs.md) |
| Where could a change have occurred? | [Seasonal confidence sets](https://github.com/chernistry/coactivity/blob/main/docs/temporal-location.md) |
| Could a publication be a repeat of an earlier source? | [Indexed content review](https://github.com/chernistry/coactivity/blob/main/docs/content-index.md) |
| How do corrections affect earlier results? | [Incremental event ledger](https://github.com/chernistry/coactivity/blob/main/docs/stream.md) |

Use `coactivity[arrow]` for optional Arrow and Parquet support on Python 3.10
or newer. See [interchange](https://github.com/chernistry/coactivity/blob/main/docs/interchange.md) for transport limits.
The [native extension](https://github.com/chernistry/coactivity/blob/main/docs/native.md) is an optional source build.
The base distribution works without a Rust toolchain.

## Install

Coactivity 0.8.0 requires Python 3.9 or newer. Install from PyPI.

```sh
python -m pip install coactivity==0.8.0
```

For Louvain communities and the modularity test, install the `community` extra.

```sh
python -m pip install 'coactivity[community]==0.8.0'
```

You can also verify a release wheel against `SHA256SUMS` and install it by path.
[GitHub releases](https://github.com/chernistry/coactivity/releases)

## Run a pairwise test

Pass a pandas DataFrame with a `DatetimeIndex` and one uniquely labeled column
per account. Finite nonzero resampled values count as active for binary overlap.
The default one-minute grid uses `resample_agg="max"` and `fill_missing="zero"`.
Use `fill_missing="nan"` to represent unobserved bins as gaps. For elapsed-time
analysis across daylight-saving transitions, use a fixed interval on a UTC grid.

```python
from coactivity import TemporalAnalyzer

analyzer = TemporalAnalyzer(
    activity_df, resample_period="1min", fill_missing="nan", max_lag_minutes=0
)
jaccard = analyzer.jaccard_perm_result(perms=999, random_state=7)
lagged = analyzer.crosscorr_perm_result(
    max_lag_minutes=2, method="spearman", perms=999, random_state=7, n_jobs=1
)
graph = lagged.to_graph(q_threshold=0.05)
```

Each `PairwiseResult` carries the tested `statistic`, `pvalues`, `qvalues`,
`support`, `observed_support` and replay metadata from one run. Lag results
also carry the signed `correlation` and `lag_seconds`. `to_graph` keeps all
accounts and includes exactly the pairs with finite q at or below the cutoff.
Edge attributes retain the full-precision statistic, p-value, q-value and
diagnostics. The default adjustment for both methods is Benjamini–Yekutieli.

The legacy `jaccard_perm_pvals` and `crosscorr_pvals_max_lag_perm` methods
still return `(pvalues, qvalues)`. `build_correlation_graph`,
`build_combined_graph` and their `GraphBuilder` counterparts remain exploratory
ways to apply thresholds and inspect communities. A union of edges from
multiple methods requires its own error analysis.

## Other analyses

- `compute_correlation_pq` returns Pearson or Spearman correlation and approximate
  p-values using a lag-1 effective sample size.
- `compute_crosscorr_with_lag` returns a signed lag diagnostic, lag in seconds
  and approximate t/Bonferroni p- and q-values. Positive lag means the row
  account follows the column account.
- `mcc_matrix`, `kappa_matrix`, `ochiai_matrix` and `overlap_matrix` compute
  descriptive binary overlap on jointly usable bins.
- `event_sync_index` measures matched activity onsets within an elapsed-time
  tolerance. `event_sync_index_perm_pvals` returns an exploratory shift reference for
  extracted onsets; its p/q values do not have the finite-circle guarantee
  documented for Jaccard and lag inference.
- `modularity_significance` tests weighted Louvain modularity under a graph null
  conditioned on labeled degrees and the weight multiset.

The method notes cover the observation policies, lag convention, finite circular
null and FDR assumptions. The walkthrough includes a seeded planted group and
two cases where shared patterns change the interpretation of a shift test.
[Statistical methods](https://github.com/chernistry/coactivity/blob/main/docs/method.md) · [Synthetic walkthrough](https://github.com/chernistry/coactivity/blob/main/docs/synthetic-walkthrough.md)

Release behavior, timing and calibration are documented separately.
[Changelog](https://github.com/chernistry/coactivity/blob/main/CHANGELOG.md) · [Validation](https://github.com/chernistry/coactivity/blob/main/docs/validation.md)

## Tests

```sh
python -m pip install -e '.[test,community]'
python -m pytest -q
```

The test extra selects pytest 9.0.3 or newer on Python 3.10 and later. On Python
3.9 the suite uses pytest 8 with a private temporary directory. If you supply
`--basetemp`, choose a private, disposable directory. [CVE-2025-71176](https://github.com/advisories/GHSA-6w46-j5rx-g56g)

The community tests require `python-louvain`.

## License

[Apache License 2.0](https://github.com/chernistry/coactivity/blob/main/LICENSE)

Station names and other catalogue details in `research/` come from third
parties. They are not covered by the Apache License and keep the
[terms of their sources](https://github.com/chernistry/coactivity/blob/main/research/fresh-rivers.md#data-licences),
some of which exclude commercial use. See
[research/NOTICE](https://github.com/chernistry/coactivity/blob/main/research/NOTICE).
