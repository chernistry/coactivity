# Seasonal change-point scan

Use `coactivity.temporal.seasonal_change_point` to ask whether a single series
has a larger change in mean count per bin than expected after preserving a
predeclared schedule. This experimental test reports a selected boundary and
one p-value for the whole scan.

For example, a support service counts jobs completed in eight consecutive
one-hour slots on each of two comparable days. Both days have full exposure.
Match slots by hour within the shift.

```python
from coactivity.temporal import seasonal_change_point

slots = [f"hour-{i}" for i in range(8)] * 2
result = seasonal_change_point([1] * 8 + [8] * 8, slots, min_segment=2)
assert result.split == 8
assert (result.before_rate, result.after_rate) == (1, 8)
assert result.tested_cuts == 13
assert result.exact_denominator == 256
assert result.exceedances == 2
assert result.p_value == 2 / 256
```

Each matched slot can swap the two observations. Only the original
arrangement and its reversal produce a maximum difference of seven.
A regular pattern such as `[8, 0, 0]` repeated at the same three slots
has p = 1, even when a split divides the schedule unevenly. In that case
the reference has no within-slot variation. An exact reference whose
maximum is constant is also marked degenerate, even if a stratum contains
distinct counts. Equal sampled maxima alone cannot establish degeneracy, so
the Monte Carlo output flags that observation separately.

## Inputs and interpretation

Supply chronological, equally exposed, fully observed bins. One zero means a
recorded bin with no events. Missing or unequal observation periods invalidate
the design. Choose the series, strata and minimum segment length before
inspecting the counts. Use an explicit UTC grid or a justified exposure
correction across clock changes. Calendar labels alone cannot repair gaps.

The null requires invariance under independently permuting bin positions
within each stratum. It preserves the seasonal label of every bin and the
count multiset in each stratum. It can break serial dependence, bursts,
day-level effects and common shocks. These effects can also explain a small
p-value. The reported split is selected in sample. The test supplies no
interval for the true boundary and identifies no cause. Its claim ceiling
allows at most a description of temporal alignment. Testing more series or
trying several schedules requires additional multiplicity control.

## Calculation and replay

For each eligible cut `k`, the first `k` bins form the left segment.
Let `S_k` denote their sum, `S` the full sum and `n` the number of bins.
The statistic is the largest value of

```text
abs(n * S_k - k * S) / (k * (n - k))
```

Both segments must contain at least `min_segment` bins. Comparisons use
integer cross-products, including when totals exceed signed 64-bit range.
An exact tie selects the earliest cut. Rates and the statistic are reported
as floating point values, so the two rates can round together for very large
counts. The integer segment totals retain the difference. Insufficient
support returns no estimate, split or p-value.

- `method="exact"` enumerates permutations of positions, including the
  identity and repeated values. The denominator is the product of the
  factorials of stratum sizes. The numerator counts maxima at least as large
  as the observed maximum.
- `method="monte_carlo"` samples uniform assignments with replacement via
  NumPy PCG64. Strata are visited in order of first appearance. Singleton
  strata consume no draws. The p-value is `(exceedances + 1) / (draws + 1)`.
  The receipt includes the seed, draw count and exceedances.
- `method="auto"` enumerates whenever feasible and otherwise uses the
  Monte Carlo reference. It defaults to 999 draws and seed zero.

For export, `result.null_model` and `result.search_context` carry the
sampling design, assumptions and complete split family. The design hash
binds the ordered stratum labels and minimum segment length. Keep the
underlying chronological counts for replay.

Limits are 4,096 bins, 10,000 exact assignments, 100,000 Monte Carlo draws
and 5,000,000 reference bin visits (bins times assignments). Individual
counts must be integers in [0, 2⁶³ − 1], seeds in [0, 2⁶⁴ − 1], and
`min_segment` in [2, 4096]. Each stratum is a nonempty string. The
[small-input tests](../tests/test_temporal.py) use rational arithmetic and
independent enumeration of every position permutation.
