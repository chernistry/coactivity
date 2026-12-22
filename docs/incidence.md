# Repeated groups and dense blocks with fixed margins

Use binary incidence when each participant has at most one membership per column.
Choose an object (such as a product) or an externally defined episode as the
column. Repeated events in the same cell do not increase support. For quantities
instead of presence use the [count model](margins.md).

```python
from coactivity.incidence import dense_blocks, incidence_tests

def panel(columns):
    return [dict(actor_id=a, event_id=f"{j}-{a}", object_id=str(j))
            for j, members in enumerate(columns) for a in members]

review = dense_blocks(panel(["abc"] * 4 + ["def"] * 4))
assert len(review) == 2 and review[0].pvalue is None
hub, = incidence_tests(panel(["ab", "ab", "ac", "ad"]), [("a","b")], unit="object")
assert hub.pvalue == 1
```

The discovery routine enumerates intersections of column supports. Each closed
set of actors shares all columns containing every member. Sets below the stated
size, repeat threshold or positive excess over the margin model are omitted.
A universal scheduler alone has zero excess. The rank measures excess shared
columns. Review coverage and use a fresh period before testing any selected set.
This search targets complete submatrices. A missing cell can break a block.

For fixed groups the test counts shared columns in every binary matrix with
the observed row degrees and column sizes. At each column, actors of equal
remaining degree are grouped separately inside and outside the proposed group.
Choosing k of n such actors has multiplicity binomial(n,k). A row still required
in every remaining column must be chosen. The recurrence adds one to support
when every proposed member is chosen. The integer histogram counts labeled
matrices, including the observed matrix. Its upper tail gives p. All declared
groups, including zero matches, share one BY adjustment. With two actors this
is also the upper tail of binary cosine similarity because both norms are fixed.
The small-table oracle independently enumerates every nonempty-margin 3 × 3
binary table. A fixed hub has no evidential value under this model.

Both routines require complete labels, one scope, unrestricted eligibility,
at most 32 actors and 32 columns, 100,000 input rows and 10,000 proposals.
They fail on excessive work instead of returning part of a search family.
For a larger design see the [conditional sampler](recurrence.md). Neither
model controls calendar shifts or eligibility restrictions. Keep the events,
group list, projection and result together. A membership snapshot binds the
analysis to the retained cells. Dropping one of these optional calls does
not change ingestion or the default workflow.
