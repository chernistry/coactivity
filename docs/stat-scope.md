# Access labels on event statistics

The event-level [order](order.md), [conditional latency](latency.md),
[count margin](margins.md) and [group recurrence](recurrence.md) APIs
preserve two labels on the returned run, each pair or group result and each
nested evidence record. The legacy `order_consistency` tuple contains the
same labeled pair results. Nested and detached `to_dict()` values include
both fields.

* `namespace` is shared by every input event. Mixing namespaces, layers or
  source systems raises `ContractError`.
* `access_tier` is the most restrictive tier across the whole input.
  In ascending order the tiers are `public`, `enriched_public` and
  `authorized_first_party`. A duplicate, missing clock, absent episode,
  missing object or unused actor can raise the tier. Eligibility filters
  and multiple-testing adjustments cannot lower it.

Both normalized events and raw mappings follow these rules. An omitted
namespace defaults to `local` and an omitted tier defaults to `public`.
Empty input has these same defaults. Each row in namespace `first_party`
must explicitly declare `authorized_first_party`, even when another row
already carries that tier. Unknown tier values and explicit nulls are invalid.

The two fields are appended to the public record constructors, preserving
existing positional arguments. Consumers comparing exact serialized field
sets or hashing complete result records must account for the added fields.
Calculation parameters, random draws and evidence selection are unchanged.

These labels describe the input declared by the caller. They grant no access.
Reading a record or calling `to_dict()` locally does not apply an export
policy. Keep detached IDs, tuples, tables and other derived values with the
parent record's labels. Apply the destination access check before export.
A raw mapping whose classification has already been removed may be
indistinguishable from public data. Supply reviewed classifications at input
and retain the original scope throughout the workflow.

Run `python -m pytest -q tests/test_stat_scope.py` for synthetic checks of
mixed tiers, filtered rows, nested evidence, defaults and deterministic replay.
