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
Use fresh output paths. The confirmation command verifies the committed
development receipt and source hashes before drawing any graph.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m benchmarks.community_selection.study development development.json
diff -u research/community-selection-results/development.json development.json
python -m benchmarks.community_selection.study holdout holdout.json
```

