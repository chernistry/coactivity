# Event and evidence contracts

`coactivity.schema` introduces an optional event interface alongside the existing
pandas API. Version `coactivity.events/v1` keeps occurrence, observation and
import times separate. Missing occurrence time stays missing. ISO timestamps
need an explicit UTC offset. Local timezone gaps are rejected. All times are
normalized to UTC without guessing a timezone.

`Event` has a namespace, an immutable event ID, a local actor label, optional
object and episode labels, multiple object links, parent event links, a source
reference, time precision and an access tier. Time quality is `event`, `inferred`,
`batch` or `unknown`. Only the first two may enter temporal calculations.
Inferred times must carry warnings. Repeated ingestion adds no activity.
Supply `object_ids` and `parent_event_ids` as arrays of labels in JSON.
Mappings are rejected, including empty mappings. Each list is sorted and
deduplicated when the event is constructed.

Frozen records own their scalar attributes. `to_dict()` and `from_dict()` retain
the schema version and normalize JSON representations. `ObjectRelation` adds
typed object relations and optional validity intervals. Graph projections are
views of those observations.

The `first_party` namespace requires the `authorized_first_party` access tier
on every event, object relation and evidence result. Protected records can
also use other namespaces. A namespace alone never grants access.

`EvidenceResult` requires support, search context, a claim ceiling and a null
model. Finite p-values require the null's preserved quantities and assumptions.
Use `method="monte_carlo"` in the null model parameters for sampled tests.
A Monte Carlo label in the model ID, method or sampling field triggers the
same checks as providing `draws`. Supply a positive integer `draws`, integer
`exceedances` from zero through `draws`, and a nonnegative integer
`deterministic_seed` on the result. Any seed repeated under that name in
the parameters must agree. The p-value must be positive and equal to
`(exceedances + 1)/(draws + 1)`. Exact enumeration can record its denominator
and exceedances without a seed.

A q-value requires a p-value, an explicit adjustment and `q_value >= p_value`.
Confirmation needs a declared correction or holdout. A holdout by itself
does not calculate a q-value. The caller must establish independence and
verify that the adjustment covers the intended family.

Automated results cannot promote evidence to coordination-supported or
responsibility. A common-management candidate is confined to the explicitly
authorized first-party namespace. Legitimate shared workflows may produce real
temporal alignment. Shared schedules, exposure and missing observations remain
alternative explanations.

`coactivity.provenance` hashes canonical JSON and checks closed acyclic
transformation receipts. SHA-256 is used through the standard library for
content integrity. It does not authenticate a source or prove its truth.
Use local aliases for source references. Keep sensitive paths and extra input
attributes out of exported artifacts. Replay receipts detect changed inputs,
parameters and outputs. They cannot validate a statistical null.

These interfaces are additive. Removing them restores the earlier pandas-only
surface without changing existing imports or numerical methods.
