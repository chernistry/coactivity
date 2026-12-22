# Synthetic referral and reward traces

`project_flows` summarizes explicit routes between fictional service desks
or retail terminals in a [ProcessLog](content-and-process.md#process-evidence).
The output is a review worksheet. No money moves, identities are linked or
decisions are executed. No statistical test is performed.

## Example

Two service episodes contain a referral from a desk to a pickup terminal
and a reward receipt. A reversal cancels the second reward.

```python
from coactivity.flows import project_flows
from coactivity.process import ProcessLog
from coactivity.schema import Event, TimeQuality

def record(key, day, kind, actor, target=None, parent=None):
    at = f"2032-01-0{day}T09:00:00Z"
    return Event(
        key, actor, at, at, kind, target_id=target,
        parent_event_ids=() if parent is None else (parent,),
        episode_id=f"day-{day}", time_quality=TimeQuality("event"),
        layer="service", source_system="synthetic",
        namespace="synthetic-flows", provenance_id=f"receipt-{key}",
    )

log = ProcessLog((
    record("a", 1, "referral", "desk", "pickup"),
    record("b", 1, "reward", "pickup", parent="a"),
    record("c", 2, "referral", "desk", "pickup"),
    record("d", 2, "reward", "pickup", parent="c"),
    record("e", 2, "reversal", "pickup", parent="d"),
))
run = project_flows(log)
route, = run.routes
assert route.rewarded_episodes == ("day-1",)
assert route.reversed_episodes == ("day-2",)
assert route.status == "abstain_insufficient_support"
assert not run.action_authorized
```

## Input and receipt rules

Use public synthetic fixtures only. Supply the namespace and source system
shown above and a single `service` or `retail` layer. The checks enforce those
declarations. They cannot verify that the data really are fictional. Use
predefined episodes and a unique `provenance_id` for each event receipt.
An event's parent may be given through `parent_event_ids` or an explicit
event-to-event `parent` relation directed from parent to child. Two carriers
of one parent edge still give just one predecessor. Other relations and
validity intervals are outside this projection.

| Event type | Required evidence |
| --- | --- |
| `referral` | A directed route from `actor_id` to `target_id`, with no event parent |
| `reward` | One referral parent and the receiving terminal as actor |
| `reversal` | One reward parent and the same actor as that reward |
| `retry` | One original referral, reward or reversal parent and the original actor |

Only referrals carry targets. The route graph within an episode must be
acyclic and have no self-referrals. Fan-in and fan-out count distinct
neighboring terminals. Parent links cannot cross episodes. Unsupported types,
invalid endpoint kinds and structural cycles raise `ContractError`.
Timestamps, shared objects and similarity never create links.

* A retry adds no support. Each referral needs exactly one reward and at
  most one reversal of that reward. A reversed reward contributes only to
  the reversed episode list.
* Missing or repeated receipt IDs, including the default `local` placeholder,
  block the affected episodes. So do multiple referrals on the same route,
  absent or competing receipts, missing or ambiguous parentage, and actor
  mismatches. Each episode retains the reasons, referral structure, event
  and relation IDs, and event receipt IDs in event order.
* An unresolved episode excludes every reward and reversal in that episode.
  Its known routes return `abstain_unresolved` even if other episodes meet
  the threshold. A receipt with no known route cannot create one.
* The minimum support is two distinct episodes with unreversed rewards.
  Increase it with `min_episodes`. Lower support gives
  `abstain_insufficient_support`. Sufficient support only yields
  `human_review`. The output conveys no authority to act.

The projection accepts at most 10,000 events, relations and inline parent
references combined. A smaller `max_records` may be supplied. Exceeding it
raises `InputLimitError` before projection. Apply separate input limits when
constructing the original log. The projection does not bound that earlier work.

## Held-out example and limits

Run `python -m pytest -q tests/test_flows.py`. The synthetic retail test gives
every event the same popular promotion. Four discovery days select routes
with at least three unreversed episodes. The frozen list is evaluated on
four later days with disjoint event, episode and receipt IDs.

The popular terminal serves a different till each day, so each route has
support one. Both a planted recurring route and an ordinary scheduled service
route have support four in each period. These outcomes show why a review
must consider normal operations, selective missing receipts and late
reversals. The exercise cannot distinguish a shared rule from another cause
of repetition, establish episode independence or validate real-world detection.
