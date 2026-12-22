# Recurrence in distinct episodes

`coactivity.recurrence.group_recurrence` counts externally defined episodes
in which every member of a supplied group is present. Other actors may also
participate. Each actor contributes at most once per episode. The result
retains one representative event ID per group member in lexical actor order.
Where there are multiple records, the smallest event ID is a stable reference.
The test uses episode membership only and makes no timing claim.

```python
from coactivity.recurrence import group_recurrence

incidents = [
    ("router", "cache"), ("router", "cache"),
    ("router", "queue"), ("router", "monitor"),
]
rows = [
    dict(event_id=f"{i}-{actor}", episode_id=str(i), actor_id=actor)
    for i, members in enumerate(incidents)
    for actor in members
]
run = group_recurrence(rows, [("router", "cache")], design="prespecified")
pair, = run.groups
assert pair.support == 2
assert pair.pvalue == 1
```

The router participates in all four incidents. Conditioning on this fact
and the cache's two appearances forces the observed recurrence. High support
alone is insufficient evidence against this reference.

## Selection and support

- The default `design="discovery"` gives counts and event references only.
- Use `"prespecified"` for a family fixed before examining the outcomes.
- For `"holdout"`, supply only the independent evaluation records and name
  the `held_out_partition`. Freeze group membership and the support threshold
  before evaluating it. The function cannot verify independence or remove
  overlap between discovery and evaluation.

A group has at least two distinct members. All declared groups enter one
adjustment in either inferential mode, including absent groups. The statistic
is the number of shared episodes if it reaches `min_support` (default 2)
and zero otherwise. Apply this same rule to every reconstructed incidence
table. Groups below threshold retain their raw support and a warning.
They have p = 1 when tested. `expected_null` is the mean **raw** support.
An entirely missing episode panel has no test. Separate namespaces, layers
and sources require separate runs.

## Reference distribution

The null is uniform over simple binary actor-by-episode tables conditional
on each actor's number of distinct episodes and each episode's size.
Pool one occurrence label for each occupied actor-episode cell and assign
labels uniformly to fixed, labeled episode slots. Reject assignments with
a duplicate actor in any episode. For each valid binary table the number
of labeled realizations is the same product of all actor-count factorials
and all episode-size factorials. This gives a uniform conditional sample
without a mixing-time assumption. Eligibility restrictions, fixed rosters
and schedules can still make these assignments inappropriate.

With at most `exact_limit` labeled assignments (default 40,320), enumerate
the full factorial, retaining multiplicities. The exact upper tail divides
inclusive exceedances by the number of accepted assignments. Larger panels
use independent PCG64 permutations with replacement. Stop at the requested
number of accepted samples B (default 999), reporting both attempts and
accepted draws. Use (1 + exceedances) / (1 + B) and BY by default. Dense
tables can have very low acceptance. If `max_attempts` (default 100,000)
runs out first, the method is `"exhausted"`. The function discards all
partial inference and retains descriptive counts with a warning.

The [small table oracle](../tests/test_recurrence.py) directly enumerates
simple four-actor, four-episode tables. Other tests cover the universal
service above, a planted triple and a failed acceptance budget.

For synthetic review benchmarks, `group_jaccard` and `group_f1` compare the
members of one predicted and one reference group. `precision_at_budget`
instead counts exact matches among the first distinct reviewed groups,
dividing by the number actually reviewed. An empty review returns `None`.
These functions do not select a matching or a review threshold.

## Work limits

`max_attempts` can be lowered from its maximum of 100,000. Before drawing,
the run charges every allowed attempt for the number of occupied actor-episode
slots. Each potentially accepted sample also costs the number of episodes
times the sum of the declared group sizes. Exact enumeration charges both
costs for each labeled assignment. See the
[shared reference limits](latency.md#work-limits). A request exceeding the
work limit raises `ContractError` before sampling. A run within the limit
can still exhaust its acceptance budget and produce only descriptive counts.
