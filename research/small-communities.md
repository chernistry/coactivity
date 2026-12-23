# Small communities

These opt-in Python APIs are under evaluation. Existing estimators, CLI defaults and saved models are unchanged. All group numbers have meaning only within a single returned mapping. The methods cannot establish a shared cause, identity or intent.

## Small weighted graphs

```python
import networkx as nx
from coactivity.partitions import guarded_partition

graph = nx.disjoint_union(nx.complete_graph(6), nx.complete_graph(18))
nx.set_edge_attributes(graph, 1.0, "weight")
labels = guarded_partition(graph)
assert labels is not None
assert len(set(labels.values())) == 2
```

Use a small, simple, undirected graph with explicit positive finite edge strengths. An absent split is represented by None. The model can discard a weaker mode of edge strengths. It fits spectral proposals, tests the fit against dispersion and triangle closure, and tries local changes to the groups. The implementation retains the accepted starting partition if a refinement fails the triangle check. Each resulting group must be connected on retained support. A disconnected reference class therefore cannot be recovered exactly. Keep insertion order and library versions fixed for reproducibility. Dense spectral calculations take quadratic memory and cubic time.

For four to ten distinct graphs on the same ordered sensors use `from coactivity.partitions import repeated_partition`, then `labels = repeated_partition(graphs)`. This estimator requires independent, equally exposed observations with fixed membership. Missing edges count as observed zeros. Never simulate additional evidence by copying graphs. The method tests for shifts and excess dispersion and can return None. Only eight layers were studied.

## Recovery evidence and limits

On 2,560 new synthetic graphs with unequal groups, the smallest group was recovered exactly in 235 cases against 208 for the previous research method and 114 for the 0.7.0 consensus. The paired gain over the previous method was 1.05 percentage points, with a 95% interval from 0.55 to 1.56. Whole partitions matched in 151 versus 89 cases. Decisions to abstain were unchanged across all 4,928 graphs, with zero offers on 96 primary small-world controls and two offers on 960 other rings. One of 112 order perturbations changed the mapping.

The gain was concentrated in groups of eight nodes. For six nodes, there were only 11 exact matches versus 10 for the previous method. Only 17 of the 1,280 six-node targets were connected even before edge filtering. On six disjoint physical feature panels from [wheat](https://doi.org/10.24432/C5H30K) and [wine](https://doi.org/10.24432/C5PC7J), both guarded versions abstained throughout. The existing consensus returned all six partitions with a mean smallest-group F1 of 0.702, without an exact match. Wheat data had previously appeared in another study. These feature panels give descriptive transfer evidence only.

With eight observations and a stable synthetic partition, the repeated method recovered 81 of 96 six-node targets versus 50 for summed-weight consensus and 72 for the previous research estimator on the same sums. It also returned a partition on two of 48 abrupt-change controls. These trials use eight times the observations of the single-graph trials. On three distinct groups of 36 stations, using eight annual temperature graphs per group, the repeated method abstained on all three. Summed-weight consensus found two of three smallest geographic groups exactly. Geography is only a proxy for weather structure and annual observations can be dependent. Prefer established methods on these real data. There is no evidence of universal improvement.

### Independent follow-up for six-node targets

A separate, fixed-size replication used 512 fresh networks with eight observations each. Exact six-node recovery was 436/512 for repeated observations, 284/512 for 0.7.0 on summed weights, 404/512 for the prior structural estimator on summed weights and 430/512 for the new guarded method on summed weights. The respective paired gains were 29.69, 6.25 and 1.17 percentage points. The last interval crossed zero (−2.15 to 4.30 points), so the test requiring improvement against all three comparators failed. This follow-up cannot establish an improvement on a single observation or on measured weather networks.
