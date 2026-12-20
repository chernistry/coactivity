# Changelog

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
