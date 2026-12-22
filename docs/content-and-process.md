# Content reuse and object traces

A synthetic batch below contains two observations of the same template from
one origin and a third observation from another origin. The source mapping
is supplied independently of the event transport. One explicit parent link
connects the first event to its retry.

```python
from coactivity.content import content_candidates
from coactivity.process import ProcessLog
from coactivity.schema import Event, ObjectRelation, TimeQuality

def sample(key, second, parents=()):
    at = f"2025-01-01T12:00:{second:02d}Z"
    return Event(
        key, "unit-" + key, at, at, "sample", object_ids=("rack", "lot"),
        parent_event_ids=parents, payload_fingerprint="template-A",
        provenance_id="receipt-" + key, time_quality=TimeQuality("event", 1),
    )

events = (sample("a", 0), sample("b", 1, ("a",)), sample("c", 4))
sources = {"a": "origin-1", "b": "origin-1", "c": "origin-2"}
run = content_candidates(events, source_ids=sources)
group, = run.fingerprints
assert group.independent_source_count == 2
assert group.source_prevalence == 1 and group.rarity_weight == 0
assert all(item.status == "candidate_only" for item in run.lineage)

retry = ObjectRelation("r", "event", "b", "retry_of", "event", "a", "receipt-r")
log = ProcessLog(events, (retry,))
assert tuple(e.event_id for e in log.cascade("a")) == ("a", "b")
assert log.object_trace("lot") == events
assert len(log.infer_episodes("rack", max_gap_seconds=1)) == 2
assert ProcessLog.from_json(log.to_json()) == log
```

## Content evidence

Supply one namespace, layer and access tier per run. The helper accepts public
and enriched public events. Explicitly group mirrored copies under the same
reviewed source ID. This mapping determines the source count. Transport
systems, repeated observations and URLs alone cannot establish independence.

For a fingerprint present at `k` of `N` distinct origins with fingerprints,
prevalence is `k/N` and the descriptive rarity weight is `1 - k/N`. A
template shared by every origin therefore has zero rarity weight, even when
two records match exactly. Similarity and prevalence remain separate so the
reviewer can see both. Pair counts and rarity weights have no calibration as
statistical tests.

The lineage view retains possible earlier matches across distinct origins.
Only occurrence clocks marked `event` qualify. Equal times and gaps smaller
than the coarser declared precision produce no directed candidate. Missing
precision adds no tolerance. Missing, inferred and batch clocks stay in the
fingerprint counts and appear in `excluded_clock_ids`. The edges form a DAG
by strict event time. Multiple predecessors, common templates and a shared
upstream source remain possible. The graph cannot identify an original
creator, copying direction or intent.

For pairwise near matches, optionally supply `texts={event_id: local_text}`.
The default compares case-folded Unicode word sets with Jaccard similarity
at a threshold of 0.8. Exact fingerprint matches take precedence. Near
matches do not merge exact groups. A trusted local `LocalSimilarity`
implementation may supply `score(left, right)` in [0, 1] and a `PluginSpec`.
Input text stays out of the returned record. The default `max_pairs=100_000`
limits the union of pairs sharing an exact fingerprint and pairs with text
available for both events. The limit is checked before scoring and counts
each pair once. Distinct fingerprints with no text need no pair comparison.
Partition larger studies explicitly and document how the partition changes
prevalence.

For indexed text joins, supplied perceptual media hashes, source-level
controls and undirected matches with uncertain clocks, see
[Indexed content comparisons](content-index.md). This is an opt-in API.
The original helper retains its event-pair budget and local plugin interface.

## Process evidence

`ProcessLog` holds one namespace and access tier. Its package-specific
`coactivity.process/v1` format retains the complete normalized events and
relations. It makes no OCEL conformance claim. JSON export and import default
to public records. The input limit defaults to 64 MiB. Only use higher
`max_access` with an authorized local destination.

* `observed_graph()` uses typed nodes and retains explicit relations, including
  retry and reversal cycles. Event object IDs project to the type `object`.
* `parent_graph()` combines `parent_event_ids` and explicit event-to-event
  `parent` records directed from parent to child. Multiple parents and children
  are permitted. A missing endpoint or parent cycle invalidates the snapshot.
* `replay()` returns a deterministic parent-first display order. Available
  events use occurrence time and then event ID as a tie-breaker. The declared
  parent order takes precedence over inconsistent clocks. `cascade(root_id)`
  includes the root and only its explicit descendants.
* `object_trace()` includes direct membership and typed event-to-object
  `involves` relations. Bounded links require a usable event clock within
  the half-open validity interval. The trace does not follow arbitrary
  relations transitively.
* `infer_episodes()` partitions the trace on adjacent occurrence gaps strictly
  larger than the supplied limit. It uses only clocks marked `event`. These
  groups are labeled inferred and leave parentage and supplied episode IDs
  unchanged.
