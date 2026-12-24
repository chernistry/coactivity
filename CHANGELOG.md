# Changelog

## 0.8.0

- `forecast_continuation` takes `rule="simple"`, and `coactivity forecast
  --method continuation` takes `--rule simple`. This rule uses the repeat
  rate of the place, pulled toward the average of the group, and sets no
  condition on other places or on how often events happen. Choose it only for
  rare events that are known to persist. If the model holds no day after a
  joint event, every forecast that this rule corrects is 0.5
  ([guide](docs/pair-forecast.md#the-simple-rule)). The default rule is
  unchanged, and so is the parameter digest in its receipts.
- The continuation forecast was tested on 396 river pairs in 20 countries
  whose rivers had no part in its design ([study](research/fresh-rivers.md)).
  On days in months without a joint event the year before, log loss with the
  default rule was 10.2% lower than with the direct two-signal model
  `all_signals`. With `rule="simple"`, which was added because of this result,
  it was 13.8% lower. Neither rule was shown to beat the default online
  `mixture` on the days it changes. A third rule failed one of its four checks
  and is not included.
- `coactivity.calibration.OnsetFeedback` corrects the daily probabilities of
  another forecaster from its past errors ([guide](docs/daily-feedback.md)).
  It needs a panel of comparable series. With few events it corrects little.
  On 74 weather stations the annual count error of event starts was 44% lower
  than with the first two of its three steps alone. The constants of the
  correction were proposed on six other weather panels, but these stations
  decided between two sets of them. The third step changes only forecasts of
  starts. In one of the four regions log loss and Brier score of starts were
  worse, log loss by 0.15%. The correction was tested behind one forecaster,
  which the package does not ship ([study](research/onset-feedback.md)).
- `coactivity.partitions.guarded_partition` finds groups in one small weighted
  graph and `repeated_partition` in four to ten graphs of the same nodes. Both
  return `None` when the evidence is weak. They abstain on most measured
  panels in the [study](research/small-communities.md), where
  `consensus_partition` stays the better choice, although it always returns a
  partition, with or without real groups. The repository holds a summary of
  these trials, but not their code or raw results, so the figures cannot be
  repeated from it. `guarded_partition` can split a graph that only links
  nearby points and has no groups. Sensors along a road or over an area give
  such graphs, so check any partition of them against another source.
  `repeated_partition` expects independent, equally exposed graphs, not
  cumulative windows, and was tested with eight.
- `consensus_partition` uses weights as shares of the largest one, to twelve
  significant digits, so multiplying all weights by a constant no longer
  changes the groups, apart from rounding at the twelfth digit. Some graphs
  get other groups than in 0.7.0, mostly when weights are tied, integer or
  multiples of a common step. The stored 0.7.0 comparison replays with the
  same scores.
- The GHCN-Daily parser is in a module without training dependencies, so
  the forecast replays run with the package dependencies.
- Site selection downloads USGS daily values from `api.waterdata.usgs.gov`.
  Set `COACTIVITY_USGS_API=legacy` for the older service.
- New site selections can exclude gauges that lie downstream of each other or
  of an earlier panel (`--skip-nested`).
- Every report in the `research/*-results` folders has a
  [record](research/replays.json) of the exact sources that reproduce it. The
  tests compare it with the current files. The reports of the rare-event
  study and of the experiments before it have none.
- Study runners report a weather safeguard with no changed prediction as
  not tested.
- Documentation states what the 0.7.0 forecast comparison does and does not
  show.

## 0.7.0

- Use [continuation forecasts](research/forecast-screen.md) for rare,
  persistent events with comparable peers. Against the direct model
  (`all_signals`, the only baseline compared), log loss fell 13.8% on cold
  months at 25 new river pairs, three of them with one gauge downstream of
  the other. The scored years overlap development, and the 99% interval
  includes zero when river regions are resampled. About 73% of the gain
  comes from 2023 (about 5% without it, with a 95% interval that includes
  zero) and 47% from one pair. Five pairs worsened. No weather prediction
  changed, so harm on weather was not tested.
- Use [consensus_partition](research/community-selection.md) with the
  community extra to combine five partitions and refit. Mean adjusted
  Rand index rose from 0.663 to 0.709 on 800 synthetic graphs at about
  6.4 times the cost. A partition alone cannot establish structure.

- Fit an optional direct seasonal model with `coactivity.channels.fit_channels`
  and reuse the JSON model with `forecast --method all_signals --model FILE`.
  The online mixture remains the default.
- Compare [local history lengths](research/history-length.md) and
  [separate process signals](research/two-signals.md) with paired intervals,
  zero-event cells and synthetic controls. README links use absolute URLs
  for the package index.
- Test a [one-year continuation correction](research/short-history.md)
  on 48 unused stations, 31 river pairs and 540 new synthetic series.
  The cross-domain acceptance check failed on weather.

## 0.6.0

- Added `coactivity forecast --method rare` and `coactivity.rare.forecast_rare`, an offline 701-parameter model trained on low-incidence synthetic streams. The general forecast default remains `mixture`.
- Added `fit_rare_calibration` for monotone local probability adjustment and `fit_rare_rate` for a smoothed reference for a prespecified group. The CLI accepts the fitted numeric JSON with `--calibration`. Validation checks the model digest, cutoff and observation support. Fits require at least 32 resolved rows.
- Six synthetic controls include a 25% event-rate case where the rare model's average prediction was only 6.50%. Use it with independent evidence of low incidence. In a separate eight-site study, calibration reduced pooled ten-bin expected calibration error by 61.2%. A seasonal rate had slightly lower Brier loss.

[Forecast and calibration guide](https://github.com/chernistry/coactivity/blob/v0.6.0/docs/pair-forecast.md) · [Synthetic controls and two eight-site studies](https://github.com/chernistry/coactivity/blob/v0.6.0/research/rare-events.md) · [Release](https://github.com/chernistry/coactivity/releases/tag/v0.6.0)

## 0.5.0

- Added `coactivity forecast` for next-window joint presence in non-personal process signals. Select the online `mixture`, `changepoint` reset filter, smoothed `history` reference or bundled `boosted` model. They run offline with the base package and abstain when observation support is inadequate.
- Added Python APIs `forecast_online`, `forecast_boosted` and `forecast_next`. The 64-window history retains unknown outcomes, requires at least 32 resolved outcomes and one in the latest eight, and carries a receipt binding input, model, horizon and output.
- Published reproducible experiments with synthetic streams and public weather data, comparing online models, Chronos-Bolt, boosted trees and neural networks. The bundled synthetic trees substantially overpredicted rare events. Training dependencies and weather models stay in the optional research environment.
- Improved GitHub Packages state checks and recovery of a missing CLI image from the verified release files.

[Forecast guide](https://github.com/chernistry/coactivity/blob/v0.5.0/docs/pair-forecast.md) · [Research comparisons](https://github.com/chernistry/coactivity/blob/v0.5.0/research/README.md) · [Release](https://github.com/chernistry/coactivity/releases/tag/v0.5.0)

## 0.4.0

- Added `coactivity.replicates.replicate_order_run` to count one vote per declared incident across repeated exports. Inspect conflicting and tied observations, which withhold the entire unit. Eligible units require an independent fair-sign reference.
- Added `coactivity coverage` and `coactivity.coverage.coverage_run` to bound shared episode counts under a supplied recording contract. Inspect gaps, uncertain timestamps and evidence constraining first-event order. The synthetic three-drill example gives bounds of one to two shared episodes.
- Added a versioned Linux amd64 CLI container built from a verified base wheel. Python package downloads, GitHub release assets and image pulls have separate counters.

[Coverage guide](https://github.com/chernistry/coactivity/blob/v0.4.0/docs/coverage.md) · [Repeated exports](https://github.com/chernistry/coactivity/blob/v0.4.0/docs/order.md#several-exports-of-one-incident) · [Release](https://github.com/chernistry/coactivity/releases/tag/v0.4.0)

## 0.3.0

- Added the offline event workflow. Analyze unsorted CSV or JSONL through the Python API or CLI, inspect a self-contained graph and timeline, and replay a versioned accepted-event manifest. Preserve occurrence, observation and import clocks. Review files include accepted source records and stay within their access boundary.
- Compare repeated event order with a fair-sign reference and conditional response delays. Check complete observation intervals and predeclared schedule regimes. Adjust across the entire declared family of pairs and window widths.
- Evaluate repeated binary memberships with exact margins, rank closed blocks and track changes across overlapping groups. Compare prespecified motifs within workflow slots and estimate plausible seasonal change locations, including no change.
- Inspect repeated text and supplied media features with source and template context. Model explicit process steps and incorporate late corrections. Compare relay and broadcast predictions as an experimental diagnostic. The results have claim limits for copying, responsibility and causality.
- Added optional Arrow/Parquet transport (Python 3.10+, PyArrow 23.0.1+) and a separate local Rust extension for packed Jaccard computations. The base package retains Python 3.9 support, the Python reference and existing time-series imports, tuple returns and fill defaults.
- Gate GitHub and PyPI publication on the same verified distributions. Preserve earlier environments for exact replay when a new code or manifest version is introduced.

[Migration guide](https://github.com/chernistry/coactivity/blob/v0.3.0/docs/event-migration.md) · [Offline walkthrough](https://github.com/chernistry/coactivity/blob/v0.3.0/docs/event-walkthrough.md) · [Release](https://github.com/chernistry/coactivity/releases/tag/v0.3.0)

## 0.2.0

- Added `jaccard_perm_result` and `crosscorr_perm_result` with same-run statistics, p/q values, alignment support and replay metadata. Graphs keep isolates, include finite q-values at or below the cutoff and retain full-precision evidence. Legacy tuple methods share the inference engines.
- Preserve missing bins through sum resampling and optional EWMA smoothing. Binary overlap uses jointly usable bins, and unresolved gaps make affected temporal tests unavailable. Recorded and usable support are separate.
- Require constant elapsed grids and floor lag and event-sync limits to whole bins. Runtime lag methods accept zero, and finite max-absolute statistics and p/q can accompany ambiguous alignment diagnostics.
- Group repeated Jaccard offsets for weighted matrix-based intersection counts, retaining duplicate weights, identity draws and inclusive exceedances. Same-input p/q arrays matched bit for bit on three measured complete-data fixtures, with end-to-end serial speedups of 2.48×, 9.19× and 20.99×.
- Replace lag workers' shared-memory mapping with read-only initializer inputs, bounded task submission, observable serial replay and actual backend metadata.
- Validate permutation budgets, FDR methods and probabilities. Graph lookups follow labels and preserve full-precision evidence, mixed object labels, large integer IDs and zero-row isolates.
- Update weighted modularity significance to use reversible proposal walks through a shared hub while preserving labeled degrees and the weight multiset. Normalize extreme finite weight scales and reject unrepresentable dynamic ranges.
- Clarify the exploratory status of censored-onset ESI shift inference. The finite-circle validity argument for raw activity alone is insufficient to establish calibration for extracted onsets.
- Reject structural cache edits before inference, make automatic intervals independent of timestamp units and report minimum record lengths and consistent boundaries.
- Generalize versioned release artifact validation and add Python 3.10 to the CI matrix. The release records 397 passing tests and all predeclared calibration gates passing across 3,000 synthetic panels.

[Methods](https://github.com/chernistry/coactivity/blob/v0.2.0/docs/method.md) · [Validation](https://github.com/chernistry/coactivity/blob/v0.2.0/docs/validation.md) · [Release](https://github.com/chernistry/coactivity/releases/tag/v0.2.0)

## 0.1.0

- Initial public Python 3.9+ release with pairwise correlation, lag search, binary overlap, circular-shift permutation tests, BH and BY false-discovery correction and graph tools. Optional `community` support adds Louvain communities.
- The seeded synthetic walkthrough evaluates 66 pairs from 12 series and builds a graph directly from the q-value matrix. Each unordered pair contributes one hypothesis, and diagonal and undefined p/q values are `NaN`.

[Synthetic walkthrough](https://github.com/chernistry/coactivity/blob/v0.1.0/docs/synthetic-walkthrough.md) · [Methods](https://github.com/chernistry/coactivity/blob/v0.1.0/docs/method.md) · [GitHub release](https://github.com/chernistry/coactivity/releases/tag/v0.1.0)
