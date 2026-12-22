from dataclasses import replace

import pytest

from coactivity import analyze_events
from coactivity.cli import demo_rows
from coactivity.multiplex import held_out_review
from coactivity.schema import ContractError, SearchContext


def pair():
    return next(
        result
        for result in analyze_events(demo_rows()).results
        if result.capability_id == "CAP-ORDER"
    )


def confirm(result, **changes):
    fields = dict(
        result_id="heldout-result",
        event_ids=("heldout-e1", "heldout-e2"),
        provenance_ids=("heldout-source",),
        search_context=SearchContext(
            "confirmation",
            features_tested=("order",),
            candidates_tested=1,
            held_out_partition="later_incidents",
            correction="by",
        ),
    )
    fields.update(changes)
    return replace(result, **fields)


def test_confirmation_probability_is_retained_without_combination():
    discovery = pair()
    confirmation = confirm(discovery)
    (review,) = held_out_review(
        [discovery],
        [confirmation],
        independence_assumption="separate incident periods with comparable observation rules",
    )
    assert review.p_value == confirmation.p_value == 0.25
    assert review.null_model == confirmation.null_model
    assert "confirmation_probability_not_multiplied" in review.warnings


def test_duplicate_layers_and_parent_sources_do_not_add_confidence():
    discovery = pair()
    for confirmation in (
        discovery,
        confirm(discovery, event_ids=discovery.event_ids),
        confirm(discovery, provenance_ids=discovery.provenance_ids),
    ):
        with pytest.raises(ContractError):
            held_out_review(
                [discovery], [confirmation], independence_assumption="asserted"
            )
    with pytest.raises(ContractError):
        held_out_review(
            [replace(discovery, parent_result_ids=("heldout-result",))],
            [confirm(discovery)],
            independence_assumption="asserted",
        )
    with pytest.raises(ContractError):
        held_out_review(
            [discovery],
            [confirm(discovery), confirm(discovery, result_id="another")],
            independence_assumption="asserted",
        )


def test_no_empty_trace_namespace_mix_or_default_private_export():
    discovery = pair()
    for changes in (
        {"namespace": "another"},
        {"event_ids": ()},
        {"access_tier": "authorized_first_party"},
    ):
        with pytest.raises(ContractError):
            held_out_review(
                [discovery],
                [confirm(discovery, **changes)],
                independence_assumption="asserted",
            )


def test_discovery_stage_and_holdout_partition_are_disjoint():
    item = pair()
    for context in (
        SearchContext("confirmation", correction="by"),
        SearchContext(
            "discovery", held_out_partition=" later_incidents ", correction="by"
        ),
    ):
        with pytest.raises(ContractError, match="discovery"):
            held_out_review(
                [replace(item, search_context=context)],
                [confirm(item)],
                independence_assumption="two prespecified clocks",
            )


def test_all_candidates_count_including_absent_holdout_and_repeated_discovery():
    from coactivity.multiplex import confirmation_family

    source = pair()
    second = replace(source, candidate_id="z", result_id="second")
    repeat = replace(source, result_id="mirror")
    result = confirmation_family(
        [source, repeat, second],
        [confirm(source)],
        independence_assumption="later panels",
    )
    assert result.family_size == 2
    assert dict(result.adjusted) == {source.candidate_id: 0.75, "z": None}
    assert result.reviews[0].p_value == 0.25
    with pytest.raises(ContractError):
        confirmation_family(
            [source],
            [confirm(source, capability_id="another")],
            independence_assumption="new panel",
        )


def test_previous_adjustments_applied_before_family_ranking():
    from coactivity.multiplex import confirmation_family

    original = pair()
    declared = [
        replace(original, candidate_id=f"c{i}", result_id=f"d{i}") for i in range(100)
    ]
    tests = [
        confirm(
            d,
            result_id=f"h{i}",
            p_value=0.001 if i < 50 else 0.0048 if i == 50 else 1.0,
            q_value=0.1 if i < 50 else None,
        )
        for i, d in enumerate(declared)
    ]
    run = confirmation_family(declared, tests, independence_assumption="later panels")
    assert min(q for _, q in run.adjusted) > 0.05
    assert run.reviews[0].p_value == 0.001 and run.reviews[0].q_value == 0.1
