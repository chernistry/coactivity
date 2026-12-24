# Recovering communities in synthetic weighted networks

## Decision before confirmation

Under the [0.7 design](validation-07.md), select **consensus_refit** by
highest mean development adjusted Rand index (ARI), with equal weight per
family and table order breaking exact ties. Compare only this method and
the shipped weighted Louvain partition once on fresh replicates. Keep the
default unchanged. If the lower endpoint of the paired 99% interval for
the mean ARI difference is positive, offer the method as an option.
Retain the result even on failure. No replacement or tuning.

[Development scores by family and source hashes](community-selection-results/development.json)
· [Generator and scoring](../benchmarks/community_selection/study.py)
· [Candidates](../benchmarks/community_selection/methods.py)

The baseline uses `community.community_louvain.best_partition` with
`weight="weight"` and `random_state=42`. With no edges the shipped code
assigns group 0 to all nodes. ARI compares pairs sharing a group in each
partition, correcting for chance at fixed group sizes. Perfect recovery
scores 1 regardless of label names. We score **all nodes**, including
isolates. Inference gets only an undirected graph with shuffled memberships,
no node or graph attributes, and one positive weight per edge. Algorithms
receive no group count or truth labels.

## Development

Each score averages 16 graphs in each of eight families, seed 94108.
These scores selected the method and cannot confirm a gain. The run took
18.82 seconds with shared intermediate computations.

| Method | Mean ARI | Hypothesis or change |
|---|---:|---|
| baseline | 0.68495 | Single seeded weighted Louvain |
| connected_split | 0.68495 | Split disconnected parts of each group |
| component_fit | 0.67093 | Estimate modularity separately in each connected component |
| best_modularity | 0.70525 | Pick the highest modularity of five seeds |
| ensemble_medoid | 0.69668 | Pick the seed with highest mean ARI against the others |
| edge_consensus | 0.70338 | Reduce weights on edges whose ends frequently separate |
| majority_components | 0.67167 | Take components of edges receiving at least three votes |
| triangle_count | 0.70576 | Multiply by one plus the number of shared neighbors |
| cosine_overlap | 0.72067 | Boost by cosine similarity of binary neighborhoods |
| jaccard_overlap | 0.71663 | Boost by intersection over union of neighborhoods |
| degree_discount | 0.70860 | Add inverse degrees of shared neighbors to the multiplier |
| weighted_overlap | 0.71235 | Boost by shared incident strength divided by the smaller strength |
| root_weights | 0.70793 | Reduce weight dispersion using square roots |
| square_weights | 0.58984 | Emphasize strong edges by squaring weights |
| cap_weights | 0.71964 | Cap at the graph's 90th weight percentile |
| balance_strength | 0.69315 | Divide by geometric mean of endpoint strengths |
| spectral_gap | 0.52280 | Regularized spectral embedding, eigengap and Lloyd clustering |
| adaptive_louvain | 0.65999 | Re-estimate resolution from degree-adjusted within and between rates |
| density_refit | 0.72380 | Refine the baseline using a fitted cost per internal pair |
| degree_refit | 0.71311 | Scale the cost by the product of node strengths |
| **consensus_refit** | **0.73142** | Refine the edge consensus using the original graph's density |

### Frozen algorithm

The [implementation](../coactivity/communities.py) uses five Louvain seeds
(42, 7, 19, 73, 101). On each existing edge count votes for its endpoints
sharing a group. Multiply the weight by (1 + votes) / 6 and run Louvain
again with seed 42. This uses edge-local agreement, avoiding a dense
co-membership matrix. The consensus idea follows
[Lancichinetti and Fortunato](https://arxiv.org/abs/1203.6093).
The final connectivity check is motivated by
[Traag, Waltman and van Eck](https://www.nature.com/articles/s41598-019-41695-z).
This procedure makes no other Leiden guarantees.

On the original graph, compute mean weight per possible within-group
pair a and between-group pair b, counting absent edges as zero.
If a > b > 0, keep a fixed cost (a − b) / log(a / b) per internal
pair. Otherwise, or if either type of pair is absent, skip the moves.
In graph order, move a node to the current or an adjacent group maximizing
the sum of incident weights into that group minus the cost times the
number of other nodes in it. Prefer staying on ties, then first encountered
neighbor group. Stop after a sweep without moves or 12 sweeps. Split each
remaining group into connected components. Isolates get singleton labels.

## Confirmation protocol

Draw 100 independent graphs per family with seed 539073. Each graph uses
NumPy's default generator initialized with [seed, family index, trial],
both indices zero-based in generator order. Each has 96–144 nodes and
4–7 groups before adjustments. Edges are independent conditional on the
latent parameters. Within and between probabilities range across families,
with lognormal weights and optional between-group attenuation. Keep all
realizations. The eight equally weighted settings are balanced groups,
sparse unequal groups, 12–16 small blocks, heterogeneous expected degrees,
disconnected halves with eight deliberate isolates, weak weighted bridges,
high weight noise and weak signal. Natural isolates retain their latent
labels. Deliberate isolates have separate singleton labels.

For each paired graph compute selected ARI minus baseline ARI. Resample
100 differences with replacement independently within each family and
average the eight means. Take percentiles 0.5 and 99.5 of 10,000 such
draws, seed 225168. This interval covers graph sampling under these
fixed generators. It cannot quantify uncertainty for other networks.

Separately evaluate 100 random graphs and 100 random graphs with hubs.
Their edge probabilities and weight laws ignore sham groups. Report
how often partitions split these graphs, group counts, largest-group
share, and mean, maximum and number above 0.10 for sham-label ARI. These
are descriptive checks outside selection and the primary interval.
A partition alone provides no confidence level or evidence of a cause.

## Reproduce

From the repository root, install the community extra. Recorded environment
was Python 3.13.12, NumPy 2.5.5, NetworkX 3.7 and python-louvain 0.16.
Use fresh output paths. The confirmation command needs a development result
made by the current sources and checks it before drawing any graph. Compared
with the stored reports, only source digests differ.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m benchmarks.community_selection.study development development.json
diff -u research/community-selection-results/development.json development.json
python -m benchmarks.community_selection.study holdout holdout.json --receipt development.json
```

## Held-out results

**The selected method passed.** After freezing the design and code at
`afc58db0a9e08d2261abd92d9963ec2550fac31f`, one
[confirmation run](community-selection-results/holdout.json) gave
mean ARI **0.70914** against **0.66321** on 800 new graphs.
The change was +0.04593 with a paired 99% interval of
[+0.03991, +0.05195]. There were 495 gains, 119 ties and 186 losses.

| Family, 100 graphs each | Louvain | Consensus with refinement | Change |
|---|---:|---:|---:|
| Balanced | 0.8993 | 0.9348 | +0.0354 |
| Sparse unequal groups | 0.6460 | 0.7281 | +0.0821 |
| Small blocks | 0.8256 | 0.8448 | +0.0192 |
| Hubs | 0.8004 | 0.8238 | +0.0234 |
| Disconnected with isolates | 0.7137 | 0.7941 | +0.0805 |
| Weak weighted bridges | 0.8739 | 0.8597 | −0.0142 |
| High weight noise | 0.5033 | 0.6400 | +0.1367 |
| Weak signal | 0.0435 | 0.0480 | +0.0045 |

Weight noise gave the largest mean gain. With many weak bridges the
method lost on 53 of 100 graphs. Even in the sparse unequal family,
trial 55 lost 0.1671 ARI. Both methods recovered little under weak
signal. Family differences are descriptive.

**Both methods formed multiple groups in all 200 null graphs.** With
homogeneous random edges they averaged 8.80 and 9.44 groups (baseline
and selected), and with random hubs 9.53 and 9.97. Mean agreement with
sham labels stayed within 0.002 of zero in every case. No null ARI
exceeded 0.10. Output groups alone cannot establish structure, identity,
intent or cause.

The full run took 43.56 seconds on one machine. Across 1,000 graphs
including nulls, partitioning took 5.75 seconds for the baseline and
37.00 seconds for the selected method (about 6.4 times as long).
The six Louvain runs dominate the work. These small networks do not
establish performance at larger scales.

### Trying the option

For exploratory analysis of noisy weighted networks, install
`coactivity[community]` and pass a simple undirected NetworkX graph
without self-loops. Give every edge a positive finite `weight` indicating
strength. Keep insertion order and package versions fixed for repeatability.

**Order and weight unit.** Partitions depend on the order in which nodes
and edges were added, and the comparison above used one order. Tied or
integer weights, such as co-occurrence counts, leave many equally good
moves. In 0.7.0 rounding decided them, so multiplying every weight by 10
could change the groups: it did so on 83 of 200 random graphs with unit
weights (networkx `gnp_random_graph(30, 0.15)`, seeds 0–199). The
current source uses weights as shares of the largest one, to twelve
significant digits, so a change of unit keeps the result, apart from
rounding at the twelfth digit. This change leaves the stored scores
above unchanged; the synthetic panel has continuous weights and does not
test tied ones.

```python
import networkx as nx
from coactivity.communities import consensus_partition

graph = nx.Graph()
graph.add_weighted_edges_from([(0, 1, 3), (1, 2, 0.2), (2, 3, 3)])
groups = consensus_partition(graph)
```

The return value maps nodes to local group numbers. The input graph
is unchanged. Keep the existing default when speed matters or many
low-weight edges connect otherwise distinct groups. Avoid treating a
partition as a significance test or a decision about any node.
