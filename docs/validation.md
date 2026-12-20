# Validation for 0.2.0

Measurements made on 20 December 2026 describe the fixed synthetic fixtures
below. They do not establish accuracy on real account data or a uniform
speedup across the library.

## Serial Jaccard performance

The preselected primary workload improved **20.99×** end to end, including
analyzer construction. All workloads retain the frozen data, seeds,
permutation counts and BY adjustment. Cached lag computation is disabled
with `max_lag_minutes=0`.

| Workload | Bins | Accounts | Draws | Before, seconds | After, seconds | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 1,440 | 12 | 200 | 0.040629 | 0.016396 | 2.48× |
| Long | 5,760 | 24 | 1,000 | 2.553411 | 0.277794 | 9.19× |
| Primary | 2,880 | 48 | 4,000 | 20.342375 | 0.969246 | 20.99× |

Values are medians of three alternating baseline/candidate runs on the same
Linux x86_64 runtime: Python 3.12.16, NumPy 2.5.5, pandas 2.2.3 and SciPy
1.17.0. OpenBLAS, OpenMP and MKL thread limits were each one. Baseline main:
`61fee23f2e90bf130bd1a34131493cf2bcc2e423`. The original frozen baseline
measured 18.643296 seconds on the primary case; the optimized median also
exceeds 10× against that earlier timing.

The complete p/q arrays matched **bit for bit** on every run of all three
workloads. The primary array digest is
`d16cde16202cf1b8271176438aa7a536a9c9c831b43f408b70829f1d87d87a5a`.
Repeated sampled shifts are grouped with their multiplicities; binary matrix
products preserve integer intersections, inclusive ties and the denominator.

This is a timing fixture, not a power fixture. Its large tested family and
limited permutation resolution can prevent a small planted group from passing
BY. Seed 19 samples three identities, raising the primary run's minimum
possible p-value to `4/4001` for 1,127 tested pairs.

[Unchanged harness](../benchmarks/benchmark_jaccard.py) ·
[All timings, runtime versions and hashes](../benchmarks/results/v0.2.0/benchmark-comparison.json).

Run with a fixed environment and single BLAS thread:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/benchmark_jaccard.py --output timing.json --repeats 3
```

The post-review code was rechecked with three further repeats of every
workload. All p/q digests still matched. Its primary end-to-end median was
0.903760 seconds (22.51× against the earlier alternating
baseline median). [Final confirmation](../benchmarks/results/v0.2.0/benchmark-final.json).

## Monte Carlo calibration

Six laws each use **500 independently seeded panels**, three accounts and
3,072 hourly bins. Each panel uses 999 draws, `fill_missing="nan"`, the full
circular shift group and BY at alpha .05. Data, masks and shifts use separate
recorded PCG64 streams. Seeds, budgets and acceptance thresholds were fixed
before evaluation. Intervals are exact 95% Clopper–Pearson intervals.

| Law | Raw prespecified pair | Any BY edge | Interpretation |
| --- | ---: | ---: | --- |
| Independent Bernoulli | 17/500, 3.4% [1.99%, 5.39%] | 9/500, 1.8% [0.83%, 3.39%] | Complete null |
| Independent circular bursts | 19/500, 3.8% [2.30%, 5.87%] | 16/500, 3.2% [1.84%, 5.14%] | Group-invariant complete null |
| Shared daily schedule | 494/500, 98.8% | 283/500, 56.6% | Misspecified unrestricted-shift null |
| Shared random day shocks | 500/500, 100% | 500/500, 100% | Marginal dependence from common context |
| One strong planted pair | 500/500, 100% | 500/500, 100% | Planted pair recovered in every panel |
| Gaps in third account | 13/500, 2.6% | 13/500, 2.6% | Only the complete first pair is eligible |

Both complete-null laws passed the predeclared upper-95%-bound threshold of
8% for the raw prespecified pair and for any BY discovery. Planted-pair recall
had a lower 95% bound of 99.26%, exceeding the required 80%. In that mixed
family, 13 panels had any false edge; mean false discovery proportion was
1.67%, with a panel-bootstrap 95% interval of [0.90%, 2.63%]. These are
fixture-specific estimates, not a generic error-control guarantee.

The schedule and shock rows are stress cases. Their frequencies are not
false-discovery estimates under the production test's null. They show why
small p-values cannot establish interaction or coordinated intent. FDR
adjustment does not repair a misspecified reference distribution.

Both pairs touching the incomplete third account were untested in all 500
panels. Their descriptive joint support remained available: 2,861–2,935 bins,
median 2,895.5. The complete pair retained all 3,072 bins.

[Runner](../examples/calibrate_jaccard.py) ·
[Full protocol and results](../benchmarks/results/v0.2.0/calibration.json) ·
[All 3,000 panel records](../benchmarks/results/v0.2.0/calibration-panels.csv).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python examples/calibrate_jaccard.py --output calibration.json
```

Calibration used the locked Python 3.12.16 environment with NumPy 2.5.5,
pandas 3.1.2 and SciPy 1.18.1. `--replicates 10` runs the same seed prefix
as a smoke check without evaluating release thresholds.

## Regression checks and examples

The integrated suite passed 397 tests with the community extra. Ruff and
the locked source-independent wheel/sdist build passed. Checks include missingness, empty inputs,
probability validation, elapsed lag limits, ambiguous diagnostics, exhaustive
small shift oracles, actual spawned workers, replay after partial pool failure,
result ownership, label-aligned graphs and release artifact/state validation.
CI covers Python 3.9–3.15, with locked tests, lint and source-independent builds.

The fixed planted-group example recovered all 10 planted edges among 66
tested pairs with no extra edges. The short example returned p = .02.
Exact null demonstrations returned p = 1/24 versus 1 for independent noon
counts, and 1/1920 versus 1/80 for common day shocks, when comparing all
hourly shifts with whole-day shifts.

## Limits still requiring evidence

- Real-world precision, recall and coordinated intent are unmeasured.
- Calibration covers Jaccard on these laws. Lag inference and weighted
  modularity have regression/oracle checks, without a comparable simulation
  calibration. Legacy censored-onset ESI reference p/q remain exploratory;
  raw circular invariance does not establish their calibration.
- The runtime claim covers serial Jaccard with cached lags disabled, not
  cross-correlation, arbitrary hardware or every input shape.
- Spawn copies inputs per worker; large-worker peak memory is unmeasured.
- General seasonal/common-shock nulls, adaptive Monte Carlo and closed FDR
  remain research directions. Research notes identify unavailable full text.
