# Explicit exploratory workflows

These interfaces are opt-in and do not change the default analysis pipeline.
They expose useful measurements while leaving unvalidated statistical claims
unavailable.

`coactivity.groups.candidate_groups` builds connected and overlapping ego
groups from the sparse candidate graph. Universal objects have zero IDF and
do not create candidate edges by default. Density is descriptive; group
recovery outside the [synthetic benchmark](discovery-validation.md) is unmeasured. Use a held-out or fully declared family in
`coactivity.recurrence.group_recurrence` before interpreting recurrence.

`coactivity.experimental.group_evolution` compares adjacent, caller-ordered
partitions by Jaccard overlap. It records splits, merges and persistence at a
declared threshold. This is a deterministic membership view, not a calibrated
community-recovery algorithm. Uncertainty in the original partitions remains
unmeasured. Changed windows or missing members can change the transitions.

`role_summary` counts first and last participation, splitting a credit between
actors tied at the earliest/latest observed time within stated precision.
Singleton episodes are excluded. Missing participants can change the apparent
roles. `source_concentration` describes source-label concentration without
asserting independent origins. `sequence_motifs` counts contiguous event-type
patterns once per external episode, skips ambiguous tied episodes and exposes
supporting event IDs. Common workflow templates are an explicit alternative;
selection-adjusted motif significance is not implemented.

`coactivity.multiplex.held_out_review` requires an explicit confirmation
partition, disjoint recorded evidence and the caller's independence
justification. It preserves the confirmation p/q and never multiplies
confidence across correlated layers. Identifier checks cannot prove statistical
independence or exclude a common external stimulus. The wrapper accepts one
confirmation test per candidate; correction across additional searches must
already be part of the design. It cannot promote a claim to responsibility or
common management.

## Late observations

`coactivity.stream.EventLedger` holds normalized events in bounded memory,
records explicit revisions, and rebuilds the same batch analysis for each
snapshot. Event and revision counts have separate limits. Late events are
identified relative to a declared watermark. A corrected event may weaken or
reverse a result; unchanged duplicate observations do not add support.

The ledger starts provisional. `seal()` requires a complete occurrence-time
boundary and rejects further updates. Final refers to that sealed operational
snapshot, not a sequential statistical guarantee. Inspecting p-values after
every update and stopping when they are small is not supported inference.
The reference implementation recomputes batches; incremental sufficient
statistics and persistence are future performance work, not claimed here.

Every interface can be removed without changing existing time-series methods.
These are general process analytics over supplied records; no data collection,
remote access, identity resolution or automatic action is included.

Candidate groups, role summaries, motifs and source summaries carry the input
namespace and highest access tier, including excluded observations. Revision
records keep the event's namespace and tier. A failed content hash leaves the
ledger unchanged. A missing event time excludes the whole episode from
contiguous motifs. A confirmation partition must differ from all named
discovery partitions. Neither distinct labels nor separate IDs establish
independence.

First and last credit use all eligible actions. A returning service may
receive both credits in one episode. Median offsets use its first arrival
only. A revision is late if either the old or new occurrence falls on or
before the watermark. The public CLI cannot replay protected bundles.
Authorized Python callers must pass the appropriate `max_access` to both
`replay_manifest` and subsequent exports.
