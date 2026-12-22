# Which empty windows actually rule out a shared episode?

A maintenance review covers three half-hour service drills. Dispatch is
recorded in all three. In one drill the queue also responds. Another drill
contains no queue event and has continuous coverage. The third export has
a five-minute gap in the queue recording.

```sh
coactivity coverage examples/coverage.json
```

The output gives **one to two shared drills** out of three. Inspect
`episodes` for the exact missing spans, coverage in microseconds and the
earliest possible and latest possible first occurrence of each seen channel.

| Episode | Joint coverage | Presence | Order |
| --- | ---: | --- | --- |
| partial | 25 minutes | possible | unresolved |
| quiet | 30 minutes | excluded | not applicable |
| recorded | 30 minutes | confirmed | dispatch first |

## Define the observation contract

Use the public [example](../examples/coverage.json) as the JSON schema.
Pass a fixed pair of different labels in `actors`, in the order of channels
`a` and `b`. Declare the roster independently of the observed events.
Include empty episodes. Their identifiers must be unique. Use offset-aware
ISO timestamps in every interval. Intervals include the start and exclude
the end on a UTC microsecond grid. Give the full window and two lists per
channel.

- `covered` lists intervals with complete recording for the event type.
  Supply an empty list where no interval has that guarantee. Overlapping
  coverage counts once. A heartbeat alone cannot establish completeness.
- `events` lists time bounds for individually documented occurrences.
  An event recorded to the minute at 08:11 occupies [08:11, 08:12) only
  if the recorder truncates to minutes. Account for clock offset and
  rounding in these bounds. A separate record may document an occurrence
  during a gap in continuous monitoring.

Every interval must be contained in its window. If the event could belong
to another episode, resolve that ambiguity before running the audit.
The CLI accepts a public document up to 8 MiB and prints the local result
including labels and timestamps. Keep documents and reports in their
original access boundary. The maximum roster is 10,000 episodes and 100,000
event and coverage spans combined.

```python
import json
from pathlib import Path
from coactivity.coverage import coverage_run

data = json.loads(Path("examples/coverage.json").read_text())
run = coverage_run(**data)
assert (run.lower, run.upper) == (1, 2)
assert run.episodes[0].b.status == "unknown"
print(run.snapshot.provenance_id)
```

The Python function also accepts a common `namespace` and `access_tier`.
Use one predeclared scope. The receipt binds the normalized pair, spans,
roster, output and software version. It cannot validate the recording plan.

## Reason about missing events

Two documented channels confirm presence even if the windows of complete
monitoring do not overlap. The estimand asks whether each channel had at
least one occurrence anywhere in the episode. One completely covered
channel without an event rules out a shared episode. Remaining episodes
are possible. Count confirmed episodes for the lower bound and add the
possible ones for the upper bound.

For a seen channel the minimum start over reported events and uncovered
intervals is the earliest possible first occurrence. The smallest event
end minus one tick is its latest possible first occurrence. Order is
resolved only when these bounds force a strict direction. A blind interval
before the first documented event can change the direction. A later gap
cannot do so on its own.

These are logical bounds under the supplied clock and recording contract.
They carry no probability or causal interpretation. Overlapping episodes
and duplicated exports need additional care. To count one vote per
predeclared incident in the sign test, use the separate
[replicate analysis](order.md#several-exports-of-one-incident).
