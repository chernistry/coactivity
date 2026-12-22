# coactivity

[![PyPI version](https://img.shields.io/pypi/v/coactivity)](https://pypi.org/project/coactivity/)
[![PyPI downloads per month](https://img.shields.io/pypi/dm/coactivity?label=PyPI%20downloads)](https://pypistats.org/packages/coactivity)
[![GitHub release asset downloads](https://img.shields.io/github/downloads/chernistry/coactivity/total?label=GitHub%20assets)](https://github.com/chernistry/coactivity/releases)
[GitHub Packages · CLI image](https://github.com/users/chernistry/packages/container/package/coactivity)

![Two synthetic activity traces and a five-node co-activity graph](docs/coactivity.svg)

Coactivity finds recurring patterns in event data. Compare timelines, trace
sequences and explore graphs while accounting for shared schedules and
missing observations. A repeated pattern can reflect an ordinary workflow.
Timing and similarity alone cannot identify a cause or establish intent.

## Research

[Joint event forecasting](research/README.md) compares online estimates,
Chronos-Bolt, neural networks and trees. Boosted trees had the best mean
Brier score on four simulated scenarios (.1955) but substantially
overpredicted rare pairs. In a separate [six-station study](research/joint-outcomes.md),
a blend of trees and neural networks scored .0920 versus .0933 for logistic
regression. We are testing calibration under changing event rates.

[Run an offline forecast](docs/pair-forecast.md) with
`coactivity forecast benchmarks/pair_forecast/example.json` from a checkout.
The default online mixture and the optional synthetic model require no
training or downloads. The weather models are research experiments.

## Try the offline event workflow

Install the base package and run a synthetic example. Analysis and replay
work offline. Use a new output directory for each analysis.

```sh
python -m pip install coactivity==0.5.0
coactivity demo --output service-review
coactivity replay service-review/manifest.json
```

Open `service-review/report.html`. Dispatch precedes the queue in all three
synthetic incidents. Either direction can repeat by chance. Under independent
fair orders two of eight possibilities are unanimous, giving **p = 0.25**.
Compare the [raw rows, graph and evidence](docs/event-walkthrough.md) with a
[response-speed control](docs/latency.md).

Use [the migration guide](docs/event-migration.md) to choose the event or
binned API, [schedule controls](docs/windows.md) to test a fixed set of
windows, or the [retail exercise](docs/discovery-validation.md) to see how
missing observations can fill a review list with false candidates.

Try the [observation coverage audit](docs/coverage.md) without installing
Python. From a checkout, run the Linux amd64 CLI with a fictional input.

```sh
docker run --rm -i --network=none ghcr.io/chernistry/coactivity:0.5.0 coverage - < examples/coverage.json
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
| Could recording gaps hide a shared episode? | [Bound presence and first-event order](docs/coverage.md) |
| Do repeated exports inflate support? | [Count once per declared incident](docs/order.md#several-exports-of-one-incident) |
| Are shared objects or episodes unusual given their popularity? | [Exact binary margins and candidate blocks](docs/incidence.md) |
| Do repeated groups change across periods? | [Membership stability and role trajectories](docs/evolution.md) |
| Are repeated sequences explained by required workflow stages? | [Slot-constrained motif tests](docs/motifs.md) |
| Where could a change have occurred? | [Seasonal confidence sets](docs/temporal-location.md) |
| Could a publication be a repeat of an earlier source? | [Indexed content review](docs/content-index.md) |
| How do corrections affect earlier results? | [Incremental event ledger](docs/stream.md) |

Use `coactivity[arrow]` for optional Arrow and Parquet support on Python 3.10
or newer. See [interchange](docs/interchange.md) for transport limits.
The [native extension](docs/native.md) is an optional source build.
The base distribution works without a Rust toolchain.

## Install

Coactivity 0.5.0 requires Python 3.9 or newer. Install from PyPI.

```sh
python -m pip install coactivity==0.5.0
```

For Louvain communities and the modularity test, install the `community` extra.

```sh
python -m pip install 'coactivity[community]==0.5.0'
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
[Statistical methods](docs/method.md) · [Synthetic walkthrough](docs/synthetic-walkthrough.md)

Release behavior, timing and calibration are documented separately.
[Changelog](CHANGELOG.md) · [Validation](docs/validation.md)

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

[Apache License 2.0](LICENSE)
