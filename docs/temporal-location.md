# Confidence sets for a single seasonal change location

`coactivity.temporal.seasonal_location_set` supplements the existing
[seasonal scan](seasonal-change.md). The scan selects an observed split.
The new function returns the complete set of locations consistent with a
prespecified single-boundary model, including a separate no-change option.
Run it on the complete series even when the scan is inconclusive.

## Model and interpretation

Use equally exposed, fully observed chronological count bins. Choose a
seasonal label for every position, a minimum segment size and a confidence
level before examining outcomes. The true parameter is either no change or
one split with both segments at least that large. A split of 7 means that
the first seven bins are on the left.

Under a proposed split, the joint distribution must be invariant to
independent permutations within each combination of seasonal label and side
of the split. The no-change hypothesis permits permutations within each
season across the full series. For example, independent counts drawn from
fixed weekday-specific distributions on each side meet the model.
Trends, serial dependence, shared shocks, multiple changes, unequal exposure
and missing bins can invalidate it. Weak effects, short segments and sparse
seasonal strata can leave many locations plausible.

For every hypothesis, compute the same maximum absolute difference in
segment means over **all** admissible cuts, including on every permuted
series. A large maximum that the proposed split cannot reproduce is evidence
against that location. The upper tail includes ties. The identity and all
multiplicities count in exact enumeration. Sampled tests use PCG64 with
replacement and `(exceedances + 1) / (draws + 1)`.

Retain each hypothesis whose p-value exceeds `1 - confidence_level`.
At the true location its rank test has rejection probability at most that
threshold under the model. Inverting the tests therefore covers the true
parameter at least at the stated level. Only the test of the true parameter
determines coverage. The individual tests are not simultaneous discovery
claims. Coverage is unconditional, including simulation randomness if a
reference is sampled. It does not apply after reporting only detected
changes, choosing among several series or optimizing the design on the
same counts.

## Reading a result

```python
from coactivity.temporal import seasonal_location_set

counts = [10, 9, 5, 2, 4, 0, 0] * 2
weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] * 2
result = seasonal_location_set(counts, weekdays, method="exact")
assert result.includes_no_change
assert result.locations == tuple(range(2, 13))
assert result.interval_hull == (2, 12)
```

Here the exact weekly schedule repeats. Each permutation preserves every
count. No change and all eleven candidate locations remain plausible.
The interval hull alone loses the no-change option and may span rejected
locations. For example, the exact 60% set for `[0, 0, 1, 0, 1, 2]` with
one common stratum retains cuts 2 and 4 and excludes 3. Use `locations`
and `includes_no_change` together. Insufficient support returns no tests and
`includes_no_change=None`.

## Coverage check and replay

The [exact coverage test](../tests/test_temporal_location.py) fixes the true
split at 7. Uniformly place two zeros among seven pre-change bins containing
five other counts of 5. Append two counts of 6. The first eight bins share a
seasonal label and the ninth has its own. All 21 possible series have equal
probability under the model. Each test at cut 7 enumerates all 5,040 labeled
assignments. At 95% confidence the set covers 20 of 21 series (95.24%).
This is exact conditional coverage for this small law. A separate test
checks every cut against an independent rational-arithmetic oracle.

Each test records its hypothesized split, preservation assumptions, sampling
method, denominator or draws, exceedances, and the design and counts digests.
The first test has `split=None`. Sampled tests use the supplied seed plus
the hypothesized cut modulo 2⁶⁴, adding zero for no change. Set the seed
independently of the data. The default is zero and the default draw count is
999. Retain the input vectors for replay. This count-only API carries no
event-level access labels. Keep its output within the input access boundary.

The existing scan's caps apply to each reference. At most 4,096 bins and
100,000 draws are accepted. Automatic mode uses exact enumeration where
the individual reference has at most 10,000 assignments and fits the
five-million-bin-visit limit. It samples otherwise. The additional
`max_work` cap, at most five million, covers the bin count times the sum of
all reference sizes, including the no-change test. Over-budget designs fail
before any sampling. Choose the design and budget before inspecting results.
