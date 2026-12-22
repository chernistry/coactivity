# Incremental event ledger

`EventLedger` maintains first-event order and exact-object matches for one
namespace, layer and source system in memory. Use one writer and serialize
reads with writes. Each event has a stable ID. No observer clock substitutes
for a missing occurrence time.

## Correct a late event

```python
from dataclasses import replace
from coactivity.ingest import normalize_events
from coactivity.stream import EventLedger

rows = [
    dict(event_id=actor, actor_id=actor, episode_id="shift", object_id="ticket",
         event_time=f"2032-01-01T08:00:{sec:02}Z",
         observed_time="2032-01-01T09:00:00Z")
    for actor, sec in (("desk", 10), ("queue", 12))
]
first, second = normalize_events(rows).events
ledger = EventLedger(window_seconds=2)
ledger.add(first)
ledger.add(second)
ledger.advance_watermark("2032-01-01T08:00:30Z")
before = ledger.pair_support("desk", "queue")
assert (before.a_first, before.object_matches) == (1, 1)
corrected = replace(second, event_time="2032-01-01T08:00:05Z")
ledger.revise(corrected, reason="corrected occurrence time")
after = ledger.pair_support("desk", "queue")
assert (after.b_first, after.object_matches) == (1, 0)
assert ledger.progress().late_revisions == 1
assert after.state == "provisional"
ledger.seal()
assert ledger.progress().state == "final"
assert ledger.snapshot().order.pairs[0].support == 1
```

`pair_support(a, b)` uses caller order and requires two distinct current
actors. It reports first counts, ties and individual event-pair-object
matches. The `support` property sums untied first counts. A missing match
can reflect missing observations. `progress()` includes accepted revision
number, current sizes and work on the last successful change. These reads
use maintained counts and do not run a hypothesis test. Both check
`max_access` (default public) against the highest tier across the ledger,
including excluded events. Each revision retains its own event tier. An
event's tier cannot be downgraded.

## What changes on a write

* For each affected episode and actor, reselect the earliest usable scan.
  Occurrence time orders arrivals and event ID breaks equal-time selection
  ties. Update signs and tie counts only against peers in the old and new
  episodes. A later duplicate can change duplicate counts without changing
  the winner. Missing episode IDs and unusable times retain separate counts.
* Remove the previous event's incident object matches and add the new ones.
  The window includes its endpoints. Same-actor comparisons count against
  the work limit and create no candidate. All events, including untimed
  observations, contribute to product prevalence. An edit to observation
  metadata or access alone skips both joins.
* A repeated identical event returns `False`. Conflicting content requires
  `revise(event, reason=...)`. Changes are staged before commit. Validation,
  content hash, comparison and index limit failures leave the last accepted
  events, counts and revision history intact. This is an in-memory guarantee.
  There is no crash recovery or concurrent transaction protocol.

The watermark only advances. An update is late if either the replaced or
new occurrence is at or before it. `seal()` requires every current occurrence
to be usable and no later than the watermark. It prevents further edits.
Neither a watermark nor a seal justifies optional stopping or repeated
statistical decisions on provisional snapshots.

## Costs and limits

| Parameter | Default | Unit |
| --- | ---: | --- |
| `max_events` | 100,000 | Current distinct event IDs |
| `max_revisions` | 1,000,000 | Successful inserts and corrections |
| `max_object_links` | 500,000 | Current distinct event-object memberships |
| `max_comparisons` | 500,000 | Each of the active order and window comparison totals separately |
| `max_update_work` | 1,000,000 | Bucket sizes charged for one update |

For each old and new object membership the update charges one unit plus the
current object bucket length when the window join needs rescanning. Each
affected episode-actor slot costs one plus its current length and the
episode's current actor count. `last_work` records this deterministic proxy.
A popular object can therefore require a scan of every current event. The
batch candidate limit of 100,000 distinct pairs also applies. No old
observations are silently evicted. Bound input sizes and reason lengths
separately because these count limits do not measure bytes.

`snapshot()` orders all accepted events, materializes current window evidence
and refits only changed order pairs from their retained episode observations.
Unchanged order fits stay cached. It recomputes rarity against current global
prevalence and applies BY across the entire eligible order family. Rebuilding
all result records, access labels, hashes and provenance still costs work
proportional to the output plus sorting. Snapshot and file export byte limits
can reject a rendering after a successful update. The accepted ledger remains
available for counts and corrections.

## Migration and replay

Existing `add`, `revise`, `snapshot`, watermark and seal calls still work.
Invalid analysis parameters now fail at construction. Comparison limits can
reject a write before a snapshot is requested. To change limits, create a
new ledger and replay the retained source records and corrections in order.
The revision hashes alone cannot reconstruct prior event bodies. Keep the
original code and runtime with previously issued manifests. The current
implementation hash includes the streaming source.

Run `python -m pytest -q tests/test_stream.py tests/test_stream_incremental.py`.
The differential oracle reruns `analyze_events` on exactly the accepted
normalized records after each generated operation. The two engines share
the scientific order fit and final bundle renderer. The comparison covers
index updates, statuses, evidence and results. Raw import quarantine,
receipt histories, persistence and incremental inference for other methods
are outside this comparison.
