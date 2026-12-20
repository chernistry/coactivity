# Statistical methods

Choose the sampling interval, missing-data policy, lag window and permutation
budget before examining pairwise results. A p-value describes evidence against
the chosen reference distribution. The same activity can have different
interpretations under different nulls.

## Resampling and support

Use a fixed-width resampling interval with constant elapsed spacing. Calendar
intervals such as month-end vary in duration. Local daily bins can vary across
daylight-saving transitions. Convert timezone-aware timestamps to UTC for a
constant elapsed grid over those transitions. Automatic interval selection
uses elapsed timestamp differences regardless of nanosecond or microsecond
storage units.

A recorded bin contains at least one nonmissing sample for that account.
With `resample_agg="sum"`, `min_count=1` keeps empty and all-null bins missing
before filling. Partially observed bins still aggregate the samples present.

| `fill_missing` | Effect on a missing bin |
| --- | --- |
| `"zero"` (default) | Imputes inactivity. The bin becomes usable. |
| `"ffill"` | Carries the last recorded value. Leading gaps remain missing. |
| `"nan"` | Preserves the gap. |

`get_observation_counts(recorded=True)` counts jointly recorded bins at lag
zero. The default call counts jointly usable bins after filling. A nonzero
usable value is active for binary overlap, and all overlap margins use bins
usable for both accounts. Zero joint support gives an undefined score.
Descriptive scores can reflect which times were observed as well as activity.

Optional exponentially weighted moving-average smoothing applies to correlation
inputs. The residual missing mask is restored afterward. A complete aligned
lag slice can still give a descriptive coefficient for a pair with fringe gaps.
Residual gaps in either account leave temporal p- and q-values and event-sync
scores undefined. Imputed bins count as usable under the selected policy.

## Pairwise statistics

| Method | Statistic and reference |
| --- | --- |
| Pearson or Spearman at lag zero | Correlation with a two-sided t approximation using lag-1 effective sample size. |
| Lagged cross-correlation | Maximum absolute correlation over the lag window. Use a full lag scan per circular draw, or the separate t/Bonferroni approximation. |
| Jaccard overlap | Joint active bins divided by bins active in either series. The test uses circular rotations. Complete idle–idle pairs are untested, and complete idle–active pairs with a positive union have p = 1. |
| Event synchronisation | Greedily match onsets within the tolerance, with at most one match per onset. Divide the match count by the geometric mean of the two onset counts. The exploratory reference rotates the later account's extracted onsets. |
| Stationary bootstrap helpers | Resample consecutive blocks of geometrically distributed length with wraparound. |

Lag and event-sync limits are floored to whole elapsed bins. On a 75-second
grid, 120 seconds admits a one-bin offset and 150 seconds admits two. A lagged
coefficient requires a complete aligned slice of at least three positions.
An onset requires adjacent inactive and active bins, so a first-bin active
value is left-censored. A complete pair with an empty onset series has an
event-sync score of zero and undefined permutation p/q.

For lagged Spearman, compute average ranks over each full account column,
then use Pearson correlation on the aligned rank slices. A positive
`lag_seconds[row, column]` means the row follows the column. The value in the
opposite orientation has the opposite sign. `max_lag_minutes=0` in the
constructor skips the cached scan. An explicit zero window in the runtime or
permutation method tests lag zero. Jaccard inference requires at least three
bins, and lag permutation inference requires at least four.

The tested statistic is the raw maximum of the absolute coefficients. The
reported signed coefficient and lag prefer the smallest absolute lag within
`1e-12` of that maximum. If both directions qualify at the chosen lag size,
lag and diagnostic support are NaN. When their signs agree, the signed
diagnostic uses the larger-magnitude coefficient. Conflicting signs give NaN.
The raw maximum and its inference can remain finite in both cases. The t
approximation uses the overlap at an exact raw winner, choosing the largest
overlap on exact ties, and Bonferroni counts the scanned offsets. Both t-based
methods rely on approximations that can be poor for sparse or dependent series.

## Circular shifts and multiple testing

The finite-circle inference contract in this section applies to Jaccard and
lagged correlation. The legacy `event_sync_index_perm_pvals` reference shifts
onsets extracted after first-bin censoring. This transformation need not
commute with rotating raw activity, so raw circular invariance does not justify
its p-values or adjusted q-values. Treat this onset reference as exploratory;
it has no general FDR guarantee. For example, on a 30-bin circle with one
fixed event and an independent uniformly rotated pair of events 15 bins apart,
first-bin censoring can produce an exact reference p-value of 1/30 in two of
the 30 phases. This exceeds a .05 rejection rate under that raw-rotation null.

For `T` bins, the test draws uniformly with replacement from the `T` circular
offsets. Rotation keeps values and cyclic ordering and places the endpoints
next to each other. Finite-sample validity requires the relative alignment to
be exchangeable under the finite rotations allowed by the null. Ordinary
stationarity of a process on a line is insufficient to justify that seam.
The assumption concerns the prepared arrays actually rotated. Causal EWMA
and forward filling can change that condition relative to the raw activity.
Fixed schedules can violate rotation invariance even for independent accounts.
Shared random day shocks can create real marginal dependence between accounts
whose activities are independent conditional on the shocks. The executable
examples demonstrate both cases. [Null examples](../examples/null_assumptions.py)

For every unordered pair the Jaccard test rotates the earlier column in input
order, and the lag test rotates the later one. The observed and null lag scans
use the same window and rank preparation. The mirrored p-value describes
that single orientation. In particular the finite-window lag test can change
when input columns are reordered.

With a precommitted budget of `B` draws, p is `(1 + GE) / (B + 1)`, where
`GE` counts surrogates at least as extreme as the observation, including ties.
For lag maxima the comparison allows an absolute `1e-12` tolerance. Repeated
shifts retain their multiplicity. Identity draws always count for finite
observations, so `I` sampled identities raise the run's p-value floor from
`1 / (B + 1)` to `(1 + I) / (B + 1)`. Complete-data Jaccard uses matrix
multiplication to count intersections. A rotation fixes each active margin,
which lets the test compare integer intersection counts directly.

Adjust finite p-values in the strict upper triangle once, then mirror the
q-values. Diagonals and untested pairs have NaN p/q. Benjamini–Yekutieli (BY)
allows dependence among the tests when true-null p-values are valid for the
tested family. A conditional interpretation requires their super-uniformity
given the eligibility set. Benjamini–Hochberg (BH) needs suitable dependence
conditions as well. Selective missingness or a misspecified shift null can
invalidate the p-values before adjustment. [Benjamini and Yekutieli, 2001](https://doi.org/10.1214/aos/1013699998)

For `m` tested pairs, a step-up crossing at rank `r` requires the ordered
p-value to be at most `alpha * r / (m * c_m)`. The factor `c_m` is 1 for BH
and the sum of reciprocals from 1 through `m` for BY. Compare this threshold
with the sampled-identity floor when interpreting an empty rejection set.
Method unions, additional effect filters and community-based selection each
define a new decision rule with its own error rate. For example, two
independent level-.05 tests have a union error probability of .0975 when both
nulls hold and each test has exact size .05.

## Result graphs and execution

`jaccard_perm_result` and `crosscorr_perm_result` return `PairwiseResult`
snapshots. Matrix reads return independent, labeled DataFrames. Metadata is
read-only and includes the effective seed and RNG, draw count, identity floor,
preprocessing, shifted side, eligibility and family sizes. Lag runs also
record the requested and effective windows.
`support` counts jointly usable bins at the reported alignment.
`observed_support` counts jointly recorded bins there. The alignment for
Jaccard is lag zero. Unresolved lag direction leaves both supports NaN.

`to_graph(q_threshold=0.05)` keeps isolates and uses the inclusive cutoff on
finite q-values. Edges carry `statistic`, `pvalue`, `qvalue`, `support` and
`weight` equal to `statistic`, plus `observed_support` when supplied. Lag runs
add `correlation` and `lag_seconds`. Finite lags also carry `lag_row` and
`lag_column` so the direction is interpretable on an undirected edge. The
graph carries its own copy of run metadata and the applied `q_threshold`.
A zero-row input retains its account labels as isolates in result graphs and
reports no tested pairs; legacy tuple methods retain their empty return. New
result calls reject changes to prepared-frame axes or account order after
initialization. Construct a new analyzer when changing input structure.
The legacy tuple methods provide p/q from the same engines. The older
threshold graph builders remain exploratory.

Lag draws are prepared in the parent process. The process pool initializes
read-only prepared data and observed maxima once per worker using Python's
current multiprocessing context. Spawn copies those inputs per worker. The
executor holds at most twice the worker limit in pending futures. Metadata
records the actual `backend` and participating `workers`. A pool infrastructure
failure warns, discards partial counts and replays the same draws serially.
Calculation errors propagate. Call a parallel run from an importable script
guarded by `if __name__ == "__main__"`, or use `n_jobs=1` to run serially.

## Weighted modularity

`modularity_significance` requires the `community` extra and a simple,
undirected, loop-free graph. Edge weights must be finite and nonnegative with
a positive finite total. Unweighted edges count as one. Extreme total scales use one common power-of-two
normalization for observed and surrogate scoring. A dynamic range that would
erase a positive weight through underflow is rejected. The null conditions
on the labeled degrees and observed weight multiset. Each compatible simple
topology is equally likely, with an independently uniform placement of those
weights across its edges.

The sampler walks from the observed topology to a hub, then starts independent
walks from that hub to each surrogate topology. Each walk uses `10 * m`
symmetric edge-switch proposals for `m` edges, holding on invalid moves. The
original weight multiset is shuffled independently onto each surrogate. All
graphs use the same weighted Louvain scoring order and seed 42. Reversibility
gives exchangeable ranks under the stated model. With `B` surrogate scores,
the p-value is one plus the number at or above the observed score, divided
by `B + 1`. Short walks can limit power, especially when few proposals move
the graph. The p-value concerns this graph model and its randomization.
[Howes, 2024 revision, Proposition 3.3](https://arxiv.org/html/2310.04924v3#S3.SS1)

## Related research

- Medovikov's 3 December 2026 dependence-maps preprint distinguishes stationary
  serial dependence from shared deterministic cycles. The review covered the
  indexed abstract and pinned author code. The full text and applicability of
  the results to these statistics remain unverified. [Abstract](https://arxiv.org/abs/2612.04858) · [Author code](https://github.com/Brainologist/dependence-maps/tree/9463446509940b95d662268831a2f909f98293c1)
- The 27 October 2026 preprint abstract by Iannucci, Matakos and Kivelä reports
  that null choice affects detectability and that dense sets alone can give
  little information about recovery of a planted operation. [Abstract](https://arxiv.org/abs/2610.37970)
- Liang and coauthors' 19 January 2026 revision studies time-shift coincidence
  tests under specific assumptions, including stationarity and mixing in one
  of its analyses. Those results concern the tests defined in that paper.
  [Preprint, v2](https://arxiv.org/html/2512.17372v2)
- Fischer, Barry and Ramdas give constructions for anytime-valid Monte Carlo
  multiple testing in their 29 April 2026 journal article. Coactivity uses
  precommitted budgets. [Electronic Journal of Statistics](https://doi.org/10.1214/26-EJS2514)
- The external R package eClosure 0.9.8, released on 14 December 2026 under
  GPL-3, provides a comparator for closed FDR procedures, including closed
  BY. [CRAN](https://cran.r-project.org/package=eClosure)
