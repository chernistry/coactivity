# First-event order across episodes

Use `coactivity.order.order_run` for repeated, externally defined episodes.
For example, two services may acknowledge the same incident. Decide what
counts as an episode, which acknowledgements are observable and which family
will be tested before comparing times. Use one namespace, layer and source
system per run. The older wide-frame API and its lag convention are unchanged.

```python
from datetime import datetime, timedelta, timezone
from coactivity.order import order_run

start = datetime(2026, 1, 1, tzinfo=timezone.utc)
events = [
    dict(event_id=f"{day}-{service}", actor_id=service, episode_id=f"incident-{day}",
         event_time=start + timedelta(days=day, seconds=delay),
         time_quality={"kind": "event", "precision_ms": 1})
    for day in range(10)
    for service, delay in (("cache", 1), ("queue", 5))
]
run = order_run(events)
pair, = run.pairs
assert (pair.x, pair.support, pair.n_ties) == (10, 10, 0)
assert pair.pvalue == 1 / 512
```

These services respond independently at fixed speeds. Their small p-value
shows how badly a fair-order reference can fit an ordinary workflow. It
does not establish interaction or causation. Shared schedules, clocks with
different resolution, unequal retry rates and selective missingness can all
favor one service. A single underlying incident split into several episodes
can also exaggerate apparent support.

## Observations and denominators

The function accepts [Event records](event-contract.md) or mappings with
the fields above. `order_consistency` returns just the tuple of pair records.
The run also counts skipped records, repeats and eligible hypotheses.

- Records without an episode are counted and skipped first. Missing occurrence
  times, batch clocks and unknown clocks are excluded. Observation and import
  clocks never replace them. Inferred times carry a warning.
- Keep the earliest usable event per actor per episode. The smallest event ID
  breaks ties within that actor for replay. Additional usable records count as
  duplicates, even if they have distinct IDs. The pair count covers just its
  shared episodes. The run count includes solitary actors too.
- Compare each unordered pair once per shared episode. A tie is an equal time
  or a gap strictly below the larger declared precision. Absent precision
  adds no tolerance. Ties retain both evidence IDs but contribute no sign.
- Actors are sorted by ID. With `n = support` untied comparisons and `x`
  instances of A first, consistency is `max(x, n-x) / n`. No comparisons
  means no score. One comparison always has consistency 1 and is explicitly
  uninformative. The default `min_support=2` excludes it from inference.
  Choosing a minimum of one gives it p = 1.

## Reference and multiplicity

Conditional on eligibility and the untied episode set, each order must be
an independent fair sign under the null. For X distributed as Binomial(n, ½),
the exact two-sided p-value is twice the lower-tail probability at
`min(x, n-x)`, capped at 1. If the numeric tail underflows, the result uses
the smallest positive float and carries a warning. The finite-sample expected
consistency is ½ plus half the central probability mass of Binomial(n−1, ½).
It equals 1 at n = 1 and 0.75 at n = 2, well above 0.5.

Every pair reaching the declared minimum enters one BY adjustment, including
balanced pairs. BH is optional under its additional dependence assumptions.
Only shared pairs are returned. Pairs with insufficient support have no p or
q. Adjusting after inspecting signs, trying multiple episode definitions or
selecting a subset of favorable candidates requires a separate design.

The [small-input tests](../tests/test_order.py) enumerate every fair sign
assignment through nine episodes. They check the two-sided tails and null
expectations without calling a binomial test as the oracle.

Both order and conditional latency count one comparison per pair per shared
episode before ties. Large episodes can create quadratically many pairs.
The default `max_comparisons=500_000` rejects the entire run before allocating
pair records if the total exceeds that limit. No candidate is silently dropped.
The number of resampled comparisons also depends on the reference budget.

## Statistical receipts

The raw pair and group records from the order, conditional latency, count
margin and recurrence modules include a typed `null_model` and
`search_context`. Both travel with each record in `to_dict()`, including
inside the serialized run. They name the preserved quantities, assumptions,
tested feature, selection stage, adjusted family size and correction. A
Monte Carlo reference also records the PCG64 seed, draws and inclusive
exceedances. An exact enumeration records its denominator separately.
These fields can be supplied directly to an `EvidenceResult`. The caller
still needs to attach the input provenance, software version, access tier
and allowed interpretation. A reference record cannot verify the design
or the independence of a declared holdout.
