# Small communities

These opt-in Python APIs are under evaluation. They change no default, command or saved model. `consensus_partition` did change in 0.8.0: it can return other groups than in 0.7.0, mostly when weights are tied, integer or multiples of a common step ([changelog](../CHANGELOG.md)). All group numbers have meaning only within a single returned mapping. The methods cannot establish a shared cause, identity or intent.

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

Use a small, simple, undirected graph with explicit positive finite edge strengths. An absent split is represented by None. The model can discard a weaker mode of edge strengths. It fits spectral proposals, tests the fit against dispersion and triangle closure, and tries local changes to the groups. The implementation retains the accepted starting partition if a refinement fails the triangle check. Each resulting group must be connected on retained support. A disconnected reference class therefore cannot be recovered exactly. Keep insertion order, the unit of the weights and library versions fixed for reproducibility: with tied weights another unit can give other groups. Dense spectral calculations take quadratic memory and cubic time.

For four to ten distinct graphs on the same ordered sensors use `from coactivity.partitions import repeated_partition`, then `labels = repeated_partition(graphs)`. This estimator requires independent, equally exposed observations with fixed membership. Missing edges count as observed zeros. Never simulate additional evidence by copying graphs. The method tests for shifts and excess dispersion and can return None. Only eight layers were studied.

## Recovery evidence and limits

The code and the reports of these trials are not in the repository, so the figures on this page cannot be repeated from it. "The predecessor" below is an unreleased earlier version of `guarded_partition`. It decides in the same way whether to return a partition and refines the groups differently.

On 2,560 new synthetic graphs with unequal groups, the smallest group was recovered exactly in 235 cases against 208 for the predecessor and 114 for the 0.7.0 consensus. The paired gain over the predecessor was 1.05 percentage points, with a 95% interval from 0.55 to 1.56. Whole partitions matched in 151 versus 89 cases. On all 4,928 graphs of the study it returned or withheld a partition in the same cases as the predecessor. Among the graphs without groups it returned one for 4 of 192 random graphs, 2 of 960 ring lattices with rewired edges and 2 of 64 graphs that link nearby points on a torus with 48 nodes. It returned none for 96 small-world graphs, 128 other graphs that link nearby points (a square with 72 nodes, a torus with 96) and 256 further random graphs. One of 112 order perturbations changed the mapping.

The gain was concentrated in groups of eight nodes. For six nodes, there were only 11 exact matches versus 10 for the predecessor. Only 17 of the 1,280 six-node targets were connected even before edge filtering. On six disjoint physical feature panels from [wheat](https://doi.org/10.24432/C5H30K) and [wine](https://doi.org/10.24432/C5PC7J), `guarded_partition` and the predecessor abstained on all six. The existing consensus returned all six partitions with a mean smallest-group F1 of 0.702, without an exact match. Wheat data had previously appeared in another study. These feature panels give descriptive transfer evidence only.

With eight observations and a stable synthetic partition, the repeated method recovered 81 of 96 six-node targets versus 50 for summed-weight consensus and 72 for the predecessor on the same sums. For eight-node targets in the same trials summed-weight consensus recovered all 96 and the repeated method 94. It also returned a partition on two of 48 abrupt-change controls. These trials use eight times the observations of the single-graph trials. On three distinct groups of 36 stations, using eight annual temperature graphs per group, the repeated method abstained on all three. Summed-weight consensus found two of three smallest geographic groups exactly. Geography is only a proxy for weather structure and annual observations can be dependent. Prefer established methods on these real data. There is no evidence of universal improvement.

### Graphs that link nearby points

On 120 later synthetic graphs that connect random points by distance and contain no groups, `guarded_partition` still returned a partition for 17. Points along a line were the hardest case with 7 of 20. With integer weights from 1 to 3 it also split 4 of 20 small-world graphs. Sensors spread evenly along a road or over an area produce such graphs, so check any partition of them against another source.

### A block model that was tried and left out

A weighted block model with a trained rule for abstaining was compared with both methods on new synthetic graphs and on 18 panels built from wheat, wine and weather data. The panels had been used during development, so their figures are descriptive.

| Data | Measure | `consensus_partition` 0.7.0 | `guarded_partition` | Block model |
|---|---|---:|---:|---:|
| 128 graphs with unequal groups | smallest group exact | 3 | 8 | 35 |
| 128 graphs with unequal groups | mean adjusted Rand index | 0.27 | 0.84 | 0.84 |
| 120 graphs that link nearby points, no groups | partition returned | 120 | 17 | 2 |
| 18 measured panels | partition returned | 18 | 3 | 8 |
| 18 measured panels | mean smallest-group F1 | 0.89 | 0.17 | 0.40 |

The block model had to match the consensus on measured panels to within 0.02 in F1. It missed that target by a wide margin, so the package does not include it. The same table shows why the consensus stays the better choice for measured data, although it always returns a partition, with or without real groups.

### Independent follow-up for six-node targets

A separate, fixed-size replication used 512 fresh networks with eight observations each. Exact six-node recovery was 436/512 for repeated observations, 284/512 for 0.7.0 on summed weights, 404/512 for the predecessor on summed weights and 430/512 for `guarded_partition` on summed weights. The respective paired gains were 29.69, 6.25 and 1.17 percentage points. The last interval crossed zero (−2.15 to 4.30 points), so the test requiring improvement against all three comparators failed. This follow-up cannot establish an improvement on a single observation or on measured weather networks.
