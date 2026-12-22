# Conditional first-event delays (experimental)

[Fair order](order.md) assumes both orders are equally likely. A service
that consistently responds in one second will precede one that takes five
seconds even when they operate independently. When external episode starts
are available, the following reference keeps each service's observed response
delays. For the records in the first-event example, run

```python
from coactivity.latency import conditional_latency_run

starts = {f"incident-{day}": start + timedelta(days=day) for day in range(10)}
controlled = conditional_latency_run(events, starts, random_state=7)
pair, = controlled.pairs
assert pair.statistic == 10 and pair.pvalue == 1
```

## What is fixed

Use a predeclared mapping from episode IDs to timezone-aware starts. Optional
`strata` map those IDs to strings such as service shifts or workload classes.
An absent required start, event before its start, or incomplete stratum
mapping is an error. The run records a digest of the normalized design.

For each pair, keep shared episode membership and the first response of A
fixed. Within each stratum independently, uniformly reassign B's first-event
delays and associated clock precision among those episodes. This preserves
each pair's marginal delay multisets. It assumes the assignment of B's delays
is exchangeable within these strata conditional on those multisets, A and
eligibility. Starts and strata inferred by inspecting the same response
orders need separate justification. Shared load, temporal drift, unequal
coverage and selection of incidents can invalidate exchangeability.

The statistic is the absolute difference between A-first and B-first counts.
Ties contribute zero. Fewer than two untied episodes gives statistic zero.
Every assignment recomputes ties and applies this rule. The family includes
all pairs reaching `min_support` **shared episodes before resolving ties**.
This count is invariant to assignment. Pairs with fewer than two untied
observations in that family have p = 1. One BY adjustment covers that family.
The fair-order test and this test form separate families.

## Exact and sampled references

For a product of stratum factorials up to `exact_limit` (default 40,320),
enumerate every assignment of labels, including identity and multiplicities
from equal values. Divide the number of statistics at least as large as
observed by the group size. Otherwise sample a fixed number B with replacement
(default 999) and use (1 + exceedances) / (1 + B). Set `exact_limit=0` to
force sampling. Each pair starts a PCG64 stream from the same declared seed.
Pair p-values can therefore be dependent. `expected_null` is the mean
statistic in the enumeration or draws. The reference is constant when the
assignment cannot change the score. A constant sample alone cannot establish
that the whole reference is constant.

## Synthetic checks

The [small-orbit tests](../tests/test_latency.py) compare every reassignment
of five labeled delays against a separate scalar oracle with and without
rounded clocks. With four scheduled workload classes repeated twice, both
services simply follow the schedule. Pooling the eight episodes gives
p = 16 / 40,320. Conditioning on the four supplied classes gives p = 1.

Run `python -m examples.calibrate_latency` for a fixed simulation with one
pair, 20 episodes per panel, 199 draws and cutoff 0.05. Seed 931 generates
separate PCG64 data and resampling streams. The observed rejection fractions
and exact 95% binomial intervals from this fixture are

| Response delays in seconds | Rejections | 95% interval |
| --- | ---: | ---: |
| Independent discrete uniforms on 0–119 and 20–139 | 6/200 | 1.11%–6.42% |
| Both services share the same random delay, B one second later | 200/200 | 98.17%–100% |

The second law can arise from a common upstream process. The results measure
only these two synthetic scenarios. They cannot establish general calibration
or distinguish direct interaction from common external causes.

## Work limits

The conditional delay, count-margin and incidence tests accept 1–100,000
sampled assignments, an `exact_limit` of 0–40,320 and a `max_null_work`
of 1–50,000,000 (default 20,000,000). Work units are deterministic estimates
of loop sizes. They do not predict wall time. Larger designs raise
`ContractError` before starting a reference. No partial family is adjusted.

For delays, sum the shared episode counts times exact or requested draws
over all eligible pairs. Exact within-stratum assignments stream through
one reusable index buffer. The [count](margins.md) and
[incidence](recurrence.md) designs use different work units.

## Balanced observation intervals

Use `complete_latency_run(events, episode_starts, episode_stops=stops,
actors=("dispatch", "queue"))` with normalized events for a predeclared
balanced panel. Every listed actor needs an observed response in every
episode. Clocks and precision must be explicit. Episodes cannot overlap.
The occurrence must fall inside the half-open episode and be observed by
the endpoint. Only equal-duration episodes in the same external stratum
can exchange delays. Read the resulting `run.pairs` and retain the design
receipt. Unequal windows can leave only the identity assignment.

Rejecting a censored panel does not make an outcome-selected sample valid.
Establish completeness independently of response times. The original
less restrictive interface remains experimental when exposure can differ.
