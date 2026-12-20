# Synthetic activity to a graph

The examples use generated labels and activity. After installing Coactivity,
copy the scripts from the release source archive to an empty directory and run
them there to exercise the installed package.

```sh
python synthetic.py
python planted_group.py
python null_assumptions.py
```

## Compare a graph with planted ground truth

The short example reports the permutation p-value for a planted pair across
240 minutes. The longer example generates 12 accounts with five in a planted
group. It tests 66 unordered pairs with a two-minute lag window and 4,000
circular draws using seed 1.

```python
from coactivity import TemporalAnalyzer
from coactivity.synthetic import generate_activity

activity, planted = generate_activity(n_accounts=12, group_size=5, n_steps=2880, seed=1)
analyzer = TemporalAnalyzer(activity, resample_period="1min", max_lag_minutes=0)
result = analyzer.crosscorr_perm_result(
    max_lag_minutes=2, method="spearman", perms=4000, random_state=1,
    n_jobs=1, fdr_method="by",
)
graph = result.to_graph(q_threshold=0.05)
print(result.metadata["tested_pairs"], result.metadata["identity_draws"])
for u, v, evidence in graph.edges(data=True):
    print(u, v, evidence["statistic"], evidence["qvalue"])
```

The graph keeps all 12 account labels and selects pairs with finite
Benjamini–Yekutieli q at or below .05. The script compares those edges with the
10 known planted pairs. Each selected edge carries the same run's full-precision
`pvalue`, `qvalue`, `statistic`, `support`, `observed_support`, `correlation`
and `lag_seconds`. Direction fields identify the row and column of a finite lag.
The p- and q-value matrices mirror the one test per unordered pair and use NaN
on diagonals and untested pairs.

## Change the shift reference

The null example directly enumerates all hourly offsets and the subgroup of
whole-day offsets. In the first fixture, two streams independently draw positive
counts at noon each day. Their binary activity profiles match the shared fixed
schedule. Exactly one in 24 hourly shifts preserves that schedule, giving an
exhaustive p-value of `1/24`. Every whole-day shift preserves it and gives
p = 1.

The second fixture has random day shocks shared across both streams. Conditional
on each day's shock the noon activity draws are independent. The shocks align
many active days, and whole-day shifts can break that alignment. In the seeded
example the exhaustive p-values are `1/1920` for all hourly offsets and `1/80`
for whole-day offsets. That result reflects the marginal dependence introduced
by the shared shocks. The example compares exact reference groups for
illustration. The production permutation methods draw a fixed number of
offsets from the full circle. [Statistical methods](method.md)
