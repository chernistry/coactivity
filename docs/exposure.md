# Comparing two exposure clocks on held-out episodes

`coactivity.exposure.compare_exposure` is an experimental CAP-DIFFUSION
comparison. A synthetic worker receives a broadcast, then a relay message,
then records a response. Does the relay clock predict response time more
accurately than the broadcast clock? Every score compares the two forecasts
on the same episodes.

## Prespecify the comparison

Declare the three service roles, training and evaluation episode IDs, and
minimum sample sizes before inspecting outcomes. Supply independent,
non-overlapping episodes from one namespace, layer and source. Every episode
needs exactly three normalized `Event` records.

| Role | Event type | Occurrence clock |
| --- | --- | --- |
| Trigger | `exposure` | Broadcast received by the worker |
| Relay | `exposure` | Relay message received by the worker |
| Worker | `response` | Worker response |

Set `target_id` on both exposures to the worker's actor label. A send time
alone cannot establish reception. Use `TimeQuality("event", precision_ms)`
with known precision. Both gaps must exceed the larger precision of their
endpoints. Every observation time must be at or after occurrence. Both
exposures must have been recorded before the response. All training outcomes
must have been observed before the first evaluation exposure.

## Synthetic broadcast control

In this example the worker responds ten seconds after the broadcast. The
relay arrives between one and five seconds after that broadcast.

```python
from datetime import datetime, timedelta, timezone

from coactivity.exposure import compare_exposure
from coactivity.schema import Event, TimeQuality

start = datetime(2025, 1, 1, tzinfo=timezone.utc)
rows = []
for i in range(10):
    for service, offset in [("feed", 0), ("relay", 1 + i % 5), ("worker", 10)]:
        instant = start + timedelta(seconds=100 * i + offset)
        rows.append(
            Event(
                event_id=f"{i}-{service}",
                episode_id=str(i),
                actor_id=service,
                event_type="response" if service == "worker" else "exposure",
                target_id=None if service == "worker" else "worker",
                event_time=instant,
                observed_time=instant,
                time_quality=TimeQuality("event", 1),
            )
        )

run = compare_exposure(
    rows,
    trigger_actor="feed",
    relay_actor="relay",
    response_actor="worker",
    train_episodes=[str(i) for i in range(5)],
    holdout_episodes=[str(i) for i in range(5, 10)],
)
assert run.status == "compared"
assert run.comparison.trigger_mae_seconds == 0
assert run.comparison.relay_mae_seconds == 1.2
assert run.comparison.gain_seconds == -1.2
```

## Calculation and uncertainty

For each clock, fit one delay using the lower median of training response
times minus that episode's exposure time. The lower median uses the earlier
of the two middle values for an even sample. Add this fixed delay to each
held-out exposure clock. Compute both absolute errors in integer microseconds.

The reported gain is the mean of the paired errors, trigger minus relay, in
seconds. A positive gain favors the relay clock. The individual losses and
the range of gains after omitting one held-out episode at a time show how
sensitive the mean is to a single episode. Both fitted delays stay fixed.
This range has no confidence level. No p-value, q-value or confidence
interval is produced.

The clocks have different forecast horizons. The relay may simply arrive
later or share a queue with the response. Real-time forecast availability,
episode independence, complete observation, stable delays and a genuine
holdout require external validation. A shared scheduler, unrecorded exposure
or a common broadcast may account for an apparent gain. Neither model tests
a causal pathway. The evidence ceiling is temporal alignment.

## Abstention and replay

Duplicate events or roles, missing clocks or roles, ambiguous order,
unverified targets, late observations, overlapping episodes and inadequate
support cause the entire comparison to abstain. Inspect `run.issues` and
the counts of complete training and evaluation episodes. No prediction is
fitted after filtering a failed episode. A malformed split, undeclared
episode or service, mixed scope or access violation raises `ContractError`.

The defaults require at least five complete episodes in each partition.
The allowed minimum is two, with up to 4,096 declared episodes per partition
and 30,000 event rows. Access defaults to public. The highest input tier
applies to the whole run through its snapshot and evidence. Preserve the
ordered design, inputs, source receipts and software version for replay.
The evidence lists eligible holdout events. The snapshot covers all rows,
including training inputs, sorted by event ID with a content digest to break
ties. The design and both sets of losses are in the evidence parameters for
a completed comparison.

The [synthetic tests](../tests/test_exposure.py) also plant a fixed seven-second
delay from relay to response. The gain changes to +1.2 seconds. In a separate
control with independent jitter and 80 evaluation episodes, the relay always
arrives first relative to the response and still loses by 2.9 seconds.

## Conditional forecast check

For one predeclared comparison, `relay_timing_test` takes the same inputs
plus an external `strata` mapping for exactly the held-out episodes. It
keeps the two fitted training delays fixed. Under the null, observed relay
offsets from the broadcast are exchangeable within each stratum conditional
on the held-out response times. Every proposed assignment must preserve
the measured order and availability of observations. Otherwise the comparison
is rejected. Incomplete panels retain the original abstention.

The upper tail of gain equals the lower tail of total absolute relay error.
The test enumerates small assignment sets with multiplicities, otherwise
uses seeded permutations with replacement and an add-one probability.
Five distinct test offsets give p = 1 for the fixed broadcast response
and 1/120 for a constant response delay after the relay. Fixing each
offset in its own stratum instead gives 1. The result is a conditional
forecast diagnostic. A shared unrecorded queue could drive both times.
The interpretation as diffusion remains experimental.
