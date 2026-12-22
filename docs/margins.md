# Actor activity and object popularity

`coactivity.margins.margin_run` compares actors' vectors of event counts.
In a retail example, terminals are actors, products are objects and a scan
is an event. The experimental reference keeps each terminal's scan volume
and each product's total number of scans.

```python
from coactivity.margins import margin_run

scans = [
    {"event_id": str(i), "actor_id": terminal, "object_id": product}
    for i, (terminal, product) in enumerate(zip("aabb", "xyxy"))
]
run = margin_run(scans)
pair, = run.pairs
assert pair.support == 2
assert pair.pvalue == 16 / 24
```

## Count model

Each retained event has one actor and one object. One namespace, layer and
source system are allowed per run. Replaying the same event ID and endpoints
adds no counts. Conflicting endpoints are errors. Distinct IDs on the same
link retain their multiplicity. Records without objects are counted separately.
Choose and document an explicit projection before analyzing multi-object
records. An event clock is unnecessary for this count-only question.

The null assigns the multiset of object labels uniformly to labeled actor
event slots, conditional on all row and column count totals. This allows
repeated links. Binary degrees, distinct actor prevalence per object,
time structure and eligibility restrictions on specific links can change.
In the four-scan example there are six ways to allocate the two x slots.
Four give both terminals one scan of each product. Uniform weighting of the
three possible count tables would give a different answer. Use this null
only when those labeled slots are exchangeable. Regional inventories or
time-limited product availability can invalidate it.

## Scores and inference

`metric="cosine"` uses the cosine of raw count vectors. The default
`"tfidf_cosine"` multiplies each count by
`1 + log((1 + A) / (1 + d))`, with A the number of declared actors and
d the number of actors with a positive count on that object. Recompute d
and the full cosine on every assignment. The upper tail includes scores
within an absolute 1e−12 of the observed value. Support counts distinct
shared objects. Their event IDs retain all repeated scans. The nonshared
counts also affect the cosine and belong in the input receipt.

Supply `actor_ids` to include a fixed universe with inactive actors.
Otherwise the universe is all actors present in the input, including those
with missing objects. All unordered pairs of positive-total actors enter
one adjustment, BY by default. A pair with no overlap has p = 1. An inactive
actor has undefined cosine and contributes no test. Choose the metric and
universe up front. Comparing several metrics needs its own adjustment.

Enumerate all labeled permutations when the factorial of the number of
retained events is at most `exact_limit` (default 40,320), counting repeated
assignments and identity. Otherwise draw with replacement from PCG64
(default seed 0 and 999 permutations) and use (1 + exceedances) / (1 + draws).
All pairs share each draw. The conditional distribution is sampled directly,
without Markov chain mixing assumptions.

The implementation uses a dense table. Before allocating it, the default
limits check 100,000 unordered pairs and 2,000,000 actor-by-object cells.
The `max_pairs` and `max_cells` settings can lower these caps. For A actors,
M objects and S retained event slots, each reference assignment costs
`S + A*M + A*A*M` work units. See the [shared reference limits](latency.md#work-limits).
The [oracle tests](../tests/test_margins.py)
cover exhaustive small assignments, a universally popular object, seeded
sampling, replayed IDs and the complete family including zero-overlap pairs.
