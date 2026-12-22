# Elapsed-time matches under a repeating schedule

Use `coactivity.windows.window_run` to compare two event streams over a fixed
observation interval. It tests each predeclared pair at each predeclared
window width. This exact CAP-TIME test includes the CAP-WINDOW family
in its search record. It uses occurrence times alone. It neither searches
for candidate pairs nor requires a shared object.

## Example with a fixed scheduler

Two synthetic services emit one event per ten-second cycle. Their clocks
differ by one second in every cycle.

```python
from datetime import datetime, timedelta, timezone

from coactivity.schema import Event, TimeQuality
from coactivity.windows import window_run

start = datetime(2025, 1, 1, tzinfo=timezone.utc)
stop = start + timedelta(seconds=40)
events = [
    Event(
        event_id=f"{actor}-{cycle}",
        actor_id=actor,
        event_time=start + timedelta(seconds=10 * cycle + delay),
        observed_time=stop,
        event_type="sample",
        time_quality=TimeQuality("event", 1),
    )
    for cycle in range(4)
    for actor, delay in (("A", 5), ("B", 6))
]
run = window_run(
    events,
    pairs=[("A", "B")],
    start=start,
    stop=stop,
    period_seconds=10,
    windows_seconds=[0.5, 1],
    coverage_complete=True,
)
narrow, wide = run.results
assert (narrow.estimate, wide.estimate) == (0, 4)
assert wide.effect_size == 0
assert wide.p_value == wide.q_value == 1
```

The one-second window matches every event. Each whole-period rotation of B
also produces four matches. The schedule alone reproduces the observed count.

## Design and exact calculation

Choose pairs, windows, start, stop and schedule before inspecting the test
data. For pairs suggested by a discovery scan, use a separate evaluation
period with no reused events or overlapping windows. Testing more schedules,
sources or alternative statistics requires accounting for those searches too.

The interval is half-open, `[start, stop)`, in elapsed UTC time. Let its
duration be `n * P`, with `n` complete periods of duration `P`. The score
for width `w` is the maximum number of one-to-one pairs satisfying
`abs(time_A - time_B) <= w`. Each event can contribute once per test.
An event before an internal period boundary can match one after the boundary.
The last instant and the first instant of the study are never adjacent
when computing a score.

The match count uses sorted timestamps. If the earliest events are too far
apart, the earlier event cannot match any later counterpart. Otherwise an
optimal matching can take those two events together. If both already have
different partners, exchanging those partners preserves feasibility because
the times are ordered. This gives a linear scan per score.

For the lexically ordered pair A, B, keep A fixed. For every integer
`j = 0, ..., n - 1`, move **all** B offsets since the start by the same
amount, `(offset + j * P) % (n * P)`. Only this transformation wraps.
It retains counts, phases within a period and cyclic gaps, including bursts.
The linear endpoint gap can change. Write `T_j` for the resulting score.

- `estimate` is `T_0` and `effect_size` is `T_0 - mean(T_j)` in matches.
- `p_value` is the fraction of rotations with `T_j >= T_0`. The identity
  and repeated arrangements count. The minimum possible value is `1 / n`.
- `q_value` uses Benjamini–Yekutieli across every declared pair × width.
  An unavailable cell contributes one only during adjustment. Its reported
  estimate, effect, p-value and q-value remain absent.

The conditional null requires that rotating B by any whole number of periods
leaves its distribution unchanged given A and the preserved schedule. Full,
equal observation and a suitable period are essential. Trends, clock drift,
daylight-saving changes, holidays, shared incidents and exposure differences
can invalidate the reference. A small probability describes unexpected timing
under these assumptions. It cannot establish interaction, intent or a cause.
The maximum claim is temporal alignment.

## Coverage and replay

Supply deduplicated `Event` records in one namespace, layer and source.
Access defaults to public. All input rows, including omissions, must be within
`max_access`. The highest input tier carries through to the snapshot, run and
results. Keep receipts and event identifiers within that scope.

Set `coverage_complete=True` only with independent evidence of full exposure
for every declared stream throughout the interval. Zero events during an
observed period are allowed. A gap in collection requires abstention via
`coverage_complete=False`. Missing, inferred, batch and unknown clocks or
unspecified precision prevent testing any affected pair. Observation and
import clocks never supply event times. A window narrower than the largest
declared precision in the pair is unavailable. Precision zero denotes exact
timestamps at the input resolution. Recorded times are compared without
jitter or an error model. A stream with no eligible events gives insufficient
support. Only one event per side is needed to define a test, so inspect the
counts before interpreting sparse estimates.

`run.omissions` lists excluded event IDs and reasons. Each evidence record
lists the eligible event IDs on both sides, including unmatched events.
`null_model.parameters` includes status, ordered actors, event counts,
width in microseconds, schedule, design hash and, for tested cells, exact
denominator, exceedances and expected matches. The snapshot binds the entire
input sorted by event ID. Keep that input and the complete design for replay.
Input order, pair orientation and window order do not affect the results.

The function accepts 2–100,000 complete periods, up to 100,000 events,
1,000 distinct unordered pairs, 100 distinct widths and 10,000 family cells.
Periods use positive integer seconds. Windows use nonnegative seconds in
whole microseconds. Both are capped at 100 billion seconds. The preflight
work estimate is the sum of eligible event counts on both sides of every
pair times the number of periods and widths. The default budget is 20 million
event visits, capped at 50 million. Invalid or oversized designs raise
`ContractError` without returning a truncated family.

## Reproducible calibration

Run `python -m examples.calibrate_windows` from the checkout. This fixed-seed
experiment uses two prespecified pairs and two widths. It estimates the
probability of any rejection under a global null and the average false
discovery proportion under a mixed alternative. It also checks recovery of
the planted pair. Intervals describe variation under those generators only.
The final counterexample deliberately violates rotation invariance with a
common activity shift. Treat a significant result under such a shift as a
reason to revisit the model.

## Known regime boundaries and sensitivity

If an external calendar divides the interval into consecutive stationary
regimes, pass `regime_lengths=(32, 32)` for two blocks of 32 periods.
The conditional law must be jointly invariant under independent rotations
of all blocks. Marginal stationarity in each regime alone is insufficient. Enumerating the product of the orbits
retains activity inside each block while scoring matches on the original
linear timeline. Both blocks must be declared in advance. Choosing boundaries
from observed coincidences requires fresh evaluation. At most 16 blocks
with at least two periods each and at most 100,000 joint assignments are
supported. The work budget includes the extra block visits.

In a synthetic example both streams turn on only in the second half.
The naive 64-period p-value is 1/64. Conditioning on the two operating
regimes gives 1. A wrong schedule can invalidate the entire curve.

`coactivity.windows.sensitivity(run, alpha=0.05)` returns the signed effect
and adjusted probability at every prespecified width for each pair.
Stable requires a positive excess and BY-adjusted support at every width.
A single width or missing cell is insufficient. The curve does not validate
the schedule or correct an unrecorded search for pairs or boundaries.
