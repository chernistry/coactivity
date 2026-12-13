# Statistical methods

Each account contributes a regularly resampled activity series. Set the sampling
interval and allowed lag window before examining pairwise results. Missing
observations should represent inactivity before zero-filling is suitable.

| Method | Reference distribution | Preserved structure |
| --- | --- | --- |
| Pearson or Spearman at lag zero | Two-sided t approximation using a lag-1 effective sample size | No simulated surrogate series |
| Maximum absolute cross-correlation across lags, parametric | Per-lag t approximation with a Bonferroni correction for the scan | No simulated surrogate series |
| Maximum absolute cross-correlation, Jaccard, and event synchronisation, permutation | Shift the relative time alignment on a circle and recompute the statistic. The lag statistic repeats the whole lag scan for each shift. | Each series keeps its observed values and cyclic order |
| Community modularity | Compare Louvain modularity with randomised graphs produced by degree-preserving edge swaps | The unweighted degree of each node |
| Stationary bootstrap helpers | Draw blocks of consecutive observations with geometrically distributed lengths and wrap around the series | Local ordering within blocks |

A circular shift treats the endpoints as adjacent and assumes the relative
alignment is exchangeable under the null. Shared hours of activity, a trend,
a burst from one source, a short observation window, or too few activity
starts can make that baseline unsuitable. Choose a window and sampling
interval with enough events and inspect the individual time series first.
The parametric approximations can be unreliable for sparse series or
dependence that is poorly described by lag-1 autocorrelation.

For multiple testing, adjust the upper triangle of finite pairwise p-values
with `bh_fdr` or `by_fdr`. The example applies Benjamini–Yekutieli to its set
of tested pairs. Permutation resolution is limited by the number of draws.
