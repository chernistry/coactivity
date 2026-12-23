# Changelog

## Unreleased

- Fit an optional direct seasonal model with `coactivity.channels.fit_channels`
  and reuse the JSON model with `forecast --method all_signals --model FILE`.
  The online mixture remains the default.
- Compare [local history lengths](research/history-length.md) and
  [separate process signals](research/two-signals.md) with paired intervals,
  zero-event cells and synthetic controls. README links use absolute URLs
  for the package index.

## 0.6.0

- Use `coactivity forecast --method rare` or `coactivity.rare.forecast_rare`
  for low-incidence joint signals. The offline model uses 701 parameters
  trained on synthetic data. The default remains `mixture`.
- Fit a local probability adjustment or a smoothed seasonal reference in
  Python and reuse it with `--calibration`. The forecast checks the model
  digest, cutoff and observation support.
- Review [six synthetic controls and two separate eight-site evaluations](research/rare-events.md).
  The rare model underestimates common events. Historical seasonal rates
  remain a strong reference.

## 0.5.0

- Forecast joint presence in the next window with `coactivity forecast`.
  Select an online mixture, a reset filter, a smoothed history reference
  or a bundled model trained on synthetic data. Each method can abstain.
- Use `forecast_online`, `forecast_boosted` or `forecast_next` in Python.
  Receipts bind the model and observation history to the forecast.
- Reproduce the [research comparisons](research/README.md), including
  neural networks, Chronos-Bolt, boosted trees and rare-event stress tests.
  Synthetic models can overpredict rare events. Research training packages
  are optional and excluded from the runtime dependencies.

## 0.4.0

- Count one vote per declared incident across repeated exports. Inspect
  conflicting and tied orders before treating the remaining units as
  independent in the sign test.
- Bound shared episode counts under incomplete observation with
  `coactivity coverage` or `coactivity.coverage.coverage_run`. Review
  recording gaps, uncertain timestamps and the evidence for first order.
- Run the base CLI from a versioned Linux container and track Python
  package downloads separately from GitHub assets and image pulls.

## 0.3.0

- Analyze unsorted event CSV and JSONL through the Python API or CLI. Open
  a self-contained graph and timeline, inspect source events and repeat
  calculations from a versioned manifest. Preserve occurrence, observation
  and import times separately. Review files include accepted events.
- Compare repeated order with a fair-sign reference and conditional response
  delays. Check complete observation intervals and predeclared schedule
  regimes. Correct across all declared pairs and window widths.
- Evaluate repeated binary memberships with exact margins, rank closed
  blocks for review and track changes across overlapping groups. Compare
  prespecified sequence motifs within workflow slots and obtain a set of
  plausible seasonal change locations, including no change.
- Review repeated text and supplied media features alongside source and
  template information. Model explicit process steps and late corrections.
  Compare relay and broadcast predictions as an experimental diagnostic.
  These methods do not establish copying, responsibility or causality.
- Use optional Arrow and Parquet transport on Python 3.10+ with PyArrow
  23.0.1 or newer. The base package retains Python 3.9 support. Test the
  optional local Rust extension for packed Jaccard computations. The Python
  reference and existing time-series imports remain available.
- See the [migration guide](docs/event-migration.md) and
  [walkthrough](docs/event-walkthrough.md). Keep prior environments for
  exact replay. A new manifest can require a different software version.

## 0.2.0

- Added `jaccard_perm_result` and `crosscorr_perm_result` for same-run statistics,
  p/q, alignment support and reproducible metadata. Result graphs keep isolates
  and use the inclusive q-value cutoff with full-precision edge evidence.
  The legacy tuple methods use the same inference engines.
- Preserved missing bins through sum resampling and optional EWMA smoothing.
  Binary overlap uses jointly usable bins, and unresolved gaps make affected
  pairs unavailable for temporal inference. Recorded and usable counts are
  available separately.
- Enforced constant elapsed grids and floored lag and event-sync limits to whole
  bins. Runtime lag methods accept zero, and ambiguous alignment diagnostics
  can coexist with finite max-absolute statistics and p/q.
- Grouped repeated Jaccard offsets for weighted matrix-based intersection counts.
  Duplicate weights, identity draws and inclusive exceedances retain their
  fixed-budget interpretation.
- Replaced lag workers' shared-memory mapping with read-only initializer inputs.
  Bounded process-pool submission, observable serial replay and actual backend
  metadata accompany seeded parallel results.
- Added explicit permutation budget, FDR method and probability validation.
  Matrix-to-graph lookups follow labels, and legacy graph evidence keeps its
  full precision.
- Updated weighted modularity significance to use reversible proposal walks
  through a shared hub while preserving labeled degrees and the weight multiset.
- Clarified that the legacy censored-onset ESI shift reference is exploratory;
  its finite-circle validity is not implied by invariance of raw activity.
- Normalized extreme finite modularity weight scales to avoid scorer overflow,
  underflow and nontermination; unrepresentable dynamic ranges are rejected.
- Preserved mixed object account labels without rounding large integer IDs.
- Preserved zero-row account isolates, rejected structural cache edits before
  new inference, and made automatic intervals independent of timestamp units.
  Result metadata now reports minimum record lengths and consistent boundaries.
- Generalized release validation for versioned build artifacts and added
  Python 3.10 to the CI test matrix.

The release validation includes timing and calibration for the measured fixtures.
[Methods](docs/method.md) · [Validation](docs/validation.md)

## 0.1.0

Initial public release of the pairwise statistics, permutation tests and graph
tools. [GitHub release](https://github.com/chernistry/coactivity/releases/tag/v0.1.0)
