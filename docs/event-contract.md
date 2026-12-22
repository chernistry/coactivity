# Event and evidence contracts

`coactivity.schema` introduces an optional event interface alongside the existing
pandas API. Version `coactivity.events/v1` keeps occurrence, observation and
import times separate. Missing occurrence time stays missing. ISO timestamps
need an explicit UTC offset; local timezone gaps are rejected. All times are
normalized to UTC without guessing a timezone.

`Event` has a namespace, an immutable event ID, a local actor label, optional
object and episode labels, multiple object links, parent event links, a source
reference, time precision and an access tier. Time quality is `event`, `inferred`,
`batch` or `unknown`. Only the first two may enter temporal calculations;
inferred times must carry warnings. Repeated ingestion is not repeated activity.

Frozen records own their scalar attributes. `to_dict()` and `from_dict()` retain
the schema version and normalize JSON representations. `ObjectRelation` adds
typed object relations and optional validity intervals. Graph projections are
views of those observations, not conclusions about people or intent.

`EvidenceResult` requires support, search context, a claim ceiling and a null
model. Finite p-values require the null's preserved quantities and assumptions.
Monte Carlo results require draws, exceedances, the deterministic seed and
`(exceedances + 1)/(draws + 1)`. Confirmation needs a declared correction or
holdout. Validation of metadata cannot establish that a claimed holdout is
independent; the caller remains responsible for the study design.

Automated results cannot promote evidence to coordination-supported or
responsibility. A common-management candidate is confined to the explicitly
authorized first-party namespace. Legitimate shared workflows may produce real
temporal alignment. Shared schedules, exposure and missing observations remain
alternative explanations.

`coactivity.provenance` hashes canonical JSON and checks closed acyclic
transformation receipts. SHA-256 is used through the standard library for
content integrity. It does not authenticate a source or prove its truth.
Use local aliases for source references; sensitive paths and extra input
attributes do not belong in exported artifacts. Replay receipts detect changed
inputs, parameters and outputs; they do not validate a statistical null.

These interfaces are additive. Removing them restores the earlier pandas-only
surface without changing existing imports or numerical methods.
