"""Explicit held-out reviews. Correlated layers never multiply confidence."""
from __future__ import annotations

from dataclasses import dataclass

from coactivity.interchange import _check_access
from coactivity.schema import AccessTier, ContractError, EvidenceResult, Record


@dataclass(frozen=True)
class LayerReview(Record):
    candidate_id: str
    discovery_result_ids: tuple[str, ...]
    confirmation_result_id: str
    p_value: float | None
    q_value: float | None
    status: str
    independence_assumption: str
    warnings: tuple[str, ...]
    null_model: object
    search_context: object
    namespace: str
    access_tier: AccessTier


def held_out_review(discovery, confirmation, *, independence_assumption: str, max_access=AccessTier.PUBLIC):
    """Keep the confirmation test unchanged after checking explicit evidence IDs.

    Disjoint identifiers cannot prove independence. The caller must justify
    the partition and common-exposure controls. Duplicate evidence is rejected.
    """
    if not isinstance(independence_assumption, str) or not independence_assumption.strip():
        raise ContractError("independence_assumption_required")
    discovery, confirmation = tuple(discovery), tuple(confirmation)
    if any(not isinstance(result, EvidenceResult) for result in (*discovery, *confirmation)):
        raise ContractError("expected_evidence_results")
    for result in (*discovery, *confirmation):
        _check_access(result, max_access)
        if not result.event_ids or not result.provenance_ids:
            raise ContractError("traceable_layer_evidence_required")
    if len({result.namespace for result in (*discovery, *confirmation)}) > 1:
        raise ContractError("layers_require_one_namespace")
    if any(item.search_context.discovery_or_confirmation != "discovery" for item in discovery):
        raise ContractError("explicit_discovery_stage_required")
    discovery_partitions = {
        item.search_context.held_out_partition.strip()
        for item in discovery if item.search_context.held_out_partition
    }
    result_ids = {result.result_id for result in discovery}
    if len(result_ids) != len(discovery):
        raise ContractError("duplicate_discovery_result")
    event_ids = {key for result in discovery for key in result.event_ids}
    provenance = {key for result in discovery for key in result.provenance_ids}
    parents = {key for result in discovery for key in result.parent_result_ids} | result_ids
    if len({result.result_id for result in confirmation}) != len(confirmation):
        raise ContractError("duplicate_confirmation_result")
    if len({result.candidate_id for result in confirmation}) != len(confirmation):
        raise ContractError("one_confirmation_test_per_candidate_required")
    output = []
    for result in confirmation:
        if (result.result_id in parents or event_ids.intersection(result.event_ids)
            or provenance.intersection(result.provenance_ids) or parents.intersection(result.parent_result_ids)):
            raise ContractError("reused_evidence_cannot_confirm_independently")
        context = result.search_context
        if context.discovery_or_confirmation != "confirmation" or not context.held_out_partition:
            raise ContractError("explicit_confirmation_partition_required")
        if context.held_out_partition.strip() in discovery_partitions:
            raise ContractError("reused_discovery_partition")
        sources = tuple(item.result_id for item in discovery if item.candidate_id == result.candidate_id)
        if not sources:
            raise ContractError("confirmation_candidate_was_not_declared")
        output.append(LayerReview(result.candidate_id, sources, result.result_id, result.p_value, result.q_value,
            "heldout_test_recorded" if result.p_value is not None else "insufficient_evidence", independence_assumption,
            ("independence_is_an_external_assumption", "confirmation_probability_not_multiplied", "common_causes_may_remain"),
            result.null_model, context, result.namespace,
            max((result.access_tier, *(item.access_tier for item in discovery)), key=list(AccessTier).index)))
    return tuple(output)
