# coactivity

![Two synthetic activity traces and a five-node co-activity graph](docs/coactivity.svg)

A small Python library that measures how closely accounts' activity over time moves together. Given one activity time series per account, it computes pairwise statistics, tests them against permutation baselines with false-discovery control, and builds a graph of the pairs that pass. It is meant for analysing data you are entitled to analyse, for example platform-side detection of coordinated accounts.

The results are statistical signals. A flagged pair means the activity patterns are unlikely under the chosen baseline, not that the accounts are operated together. Every result needs review by a person who knows the context.

## Install

Requires Python 3.9 or newer. Download a wheel from the
[GitHub release](https://github.com/chernistry/coactivity/releases) and verify it
against the release's `SHA256SUMS`, then install the wheel by path.

```sh
python -m pip install ./coactivity-0.1.0-py3-none-any.whl
python -m pip install './coactivity-0.1.0-py3-none-any.whl[community]'
```

From a checkout, use `python -m pip install .` or
`python -m pip install '.[community]'`. The community extra adds
python-louvain for community detection.

## Input format

A pandas DataFrame with a `DatetimeIndex` (timestamps of activity, e.g. one row per observed event or per time step) and one column per account. Values are 0/1 or booleans: 1 means the account was active at that time. The frame is resampled to `resample_period` (default `1min`) using `resample_agg` (`max`, `mean`, `sum`, `any`); missing steps are filled with zero by default (`fill_missing`).

    from coactivity import TemporalAnalyzer

    analyzer = TemporalAnalyzer(activity_df, resample_period="1min", max_lag_minutes=5)
    analyzer.get_correlation_matrix()
    analyzer.get_jaccard_matrix()

See the [methods and assumptions](docs/method.md) before interpreting pairwise tests.

## What it computes

All results are account-by-account DataFrames unless noted.

- Correlation (Spearman or Pearson) of the resampled series, with t-based p-values that use an effective sample size adjusted for lag-1 autocorrelation (`compute_correlation_pq`).
- Lagged cross-correlation: the largest absolute correlation over lags up to `max_lag_minutes`, the lag where it occurs, and t-based p-values with a Bonferroni correction over the lags tried.
- Permutation p-values for that maximum (`crosscorr_pvals_max_lag_perm`): circular time shifts keep each series' own autocorrelation.
- Jaccard index of the active periods, and a circular-shift permutation test for it (`jaccard_perm_pvals`).
- Other overlap indices on the active/inactive series: Matthews correlation (`mcc_matrix`), Cohen's kappa (`kappa_matrix`), Ochiai (`ochiai_matrix`), overlap coefficient (`overlap_matrix`).
- Event synchronisation index: the share of activity-start events that have a counterpart within `tau_seconds` in the other series, and its permutation test (`event_sync_index`, `event_sync_index_perm_pvals`).
- False-discovery control: Benjamini-Hochberg and Benjamini-Yekutieli (`coactivity.core.stats_utils.bh_fdr`, `by_fdr`). Stationary-bootstrap helpers are in the same module.
- Graph of pairs above thresholds (`build_correlation_graph`, `build_combined_graph`, or `GraphBuilder` directly), with Louvain communities and a modularity test against a degree-preserving null (needs the `community` extra).

## Synthetic walkthrough

The [walkthrough](docs/synthetic-walkthrough.md) uses seeded activity for 12
synthetic accounts, tests 66 pairs and turns BY-significant pairs into an
undirected NetworkX graph. It uses the same lag window and correlation method
for the observed statistic and every circular shift.

## Tests

    python3 -m pytest -q

On Python 3.10 and newer, install the test extra for pytest 9.0.3 or
newer. Python 3.9 still needs pytest 8. This suite puts its temporary files
inside a private directory on older pytest versions to mitigate
[CVE-2025-71176](https://github.com/advisories/GHSA-6w46-j5rx-g56g).
If you pass your own `--basetemp`, choose a private, disposable directory.

The community-detection tests are skipped when python-louvain is not installed.

## What it does not do

- It does not collect data. You supply the activity series.
- It does not identify people. Accounts are labels; nothing links an account to a person.
- It does not decide that accounts are coordinated. It reports statistics and p-values.
- It does not model time-of-day or weekly rhythms; accounts that are simply active at the same hours can score as similar.
- Parametric p-values (correlation, lagged cross-correlation) are approximations; prefer the permutation versions where the series are strongly autocorrelated.

## Known limitations

- Pairwise p- and q-value matrices use NaN for untested or undefined pairs and for the diagonal. FDR is applied once to the upper triangle of tested hypotheses, then q-values are mirrored. A constant series cannot supply a valid lagged correlation.
- Permutation resolution is limited by the number of draws, and the resulting signals are not evidence of common identity or intent.

## License

See `LICENSE`.
