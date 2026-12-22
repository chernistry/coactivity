"""Order oracles enumerate labels independently of the binomial implementation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from itertools import product

import pytest

from coactivity.order import order_consistency, order_run
from coactivity.schema import ContractError, Event, TimeQuality


START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def event(actor, episode, ms, *, key=None, kind="event", precision=0, **kwargs):
    return Event(
        event_id=key or f"{episode}-{actor}",
        actor_id=actor,
        event_time=START + timedelta(milliseconds=ms) if ms is not None else None,
        episode_id=episode,
        observed_time=START + timedelta(hours=1),
        event_type="acknowledged",
        time_quality=TimeQuality(kind, precision),
        **kwargs,
    )


def paired(n, x):
    return [
        event(actor, str(i), ms)
        for i in range(n)
        for actor, ms in [("a", 1 if i < x else 3), ("b", 2)]
    ]


@pytest.mark.parametrize("n", range(1, 10))
def test_all_small_sign_experiments(n):
    scores = [
        max(sum(labels), n - sum(labels)) / n for labels in product((0, 1), repeat=n)
    ]
    for x in range(n + 1):
        (pair,) = order_consistency(paired(n, x), min_support=1)
        assert (pair.support, pair.x, pair.n_ties) == (n, x, 0)
        assert pair.consistency == max(x, n - x) / n
        assert pair.expected_null == pytest.approx(sum(scores) / len(scores))
        tail = sum(score >= pair.consistency for score in scores) / len(scores)
        assert pair.pvalue == pytest.approx(tail)
        assert pair.qvalue == pair.pvalue
        assert pair.status == ("uninformative" if n == 1 else "tested")


def test_one_observation_per_actor_per_episode_and_evidence_replay():
    records = [
        event("a", "e1", 30, key="late"),
        event("a", "e1", 1, key="early-2"),
        event("b", "e1", 10),
        event("a", "e1", 1, key="early-1"),
        event("b", "e2", 10),
        event("a", "e2", 30, kind="inferred"),
        event("b", "e3", 10),
        event("a", "e3", 10),
        event("b", "solo", 40),
        event("b", "solo", 50, key="again"),
    ]
    run = order_run(records)
    assert run == order_run(item.to_dict() for item in reversed(records))
    (pair,) = run.pairs
    assert run.duplicate_count == 3 and pair.duplicate_count == 2
    assert (pair.support, pair.x, pair.n_ties) == (2, 1, 1)
    assert pair.event_ids == ("early-1", "e1-b", "e2-a", "e2-b", "e3-a", "e3-b")
    assert [item.ordering for item in pair.evidence] == ["a_first", "b_first", "tie"]
    assert pair.warnings == ("inferred_event_time", "tied_times")
    assert pair.pvalue == 1 and pair.consistency == 0.5


def test_precision_uses_strict_boundary_and_never_substitutes_observation_time():
    records = [
        event("a", "e1", 1),
        event("b", "e1", 1000, precision=1000),
        event("a", "e2", 1),
        event("b", "e2", 1001, precision=1000),
        event("a", "e3", 1),
        event("b", "e3", 5, kind="batch"),
        event("a", "e4", 1),
        event("b", "e4", None, kind="unknown"),
        event("b", None, 5),
    ]
    run = order_run(records)
    assert (run.n_events, run.n_unusable_time, run.n_missing_episode) == (9, 2, 1)
    assert run.family_size == 0 and run.candidate_pairs == 1
    (pair,) = run.pairs
    assert (pair.x, pair.support, pair.n_ties) == (1, 1, 1)
    assert pair.status == "uninformative"
    assert pair.consistency == pair.expected_null == 1
    assert pair.pvalue is pair.qvalue is None
    assert {"batch_time_excluded", "finite_time_precision"} <= set(pair.warnings)
    assert order_run(records[-1:]).n_missing_episode == 1
    assert order_run([]).pairs == ()


def test_ties_only_and_minimum_support_are_not_in_the_family():
    records = paired(2, 2) + [event("a", "e", 1), event("c", "e", 1)]
    ab, ac = order_consistency(records, min_support=3)
    assert ab.status == "insufficient_support"
    assert ac.status == "ties_only" and ac.n_ties == 1
    assert ac.consistency is ac.expected_null is None
    assert ab.pvalue is ac.pvalue is ab.qvalue is ac.qvalue is None
    assert ab.family_size == ac.family_size == 0


@pytest.mark.parametrize("method,factor", [("by", 1 + 1 / 2 + 1 / 3), ("bh", 1)])
def test_full_family_includes_balanced_pairs(method, factor):
    # C alternates before and after both other actors. There are three
    # eligible hypotheses even if a report displays only the first.
    records = paired(10, 10) + [event("c", str(i), i % 2 * 4) for i in range(10)]
    ab, ac, bc = order_consistency(records, fdr_method=method)
    assert (ab.actor_a, ab.actor_b) == ("a", "b")
    assert ab.family_size == 3 and ab.pvalue == 1 / 512
    assert ab.qvalue == pytest.approx(3 * factor / 512)
    assert ac.qvalue == bc.qvalue == 1
    (swapped,) = order_consistency(paired(10, 0))
    assert swapped.x == 0 and swapped.pvalue == ab.pvalue
    assert swapped.consistency == ab.consistency


def test_probability_underflow_is_positive_and_flagged():
    (pair,) = order_consistency(paired(1100, 1100))
    assert 0 < pair.pvalue < 1e-300
    assert "pvalue_at_float_floor" in pair.warnings


@pytest.mark.parametrize("field", ["layer", "namespace", "source_system"])
def test_mixed_scopes_and_conflicting_event_ids_are_rejected(field):
    with pytest.raises(ContractError, match="requires_one"):
        order_run([event("a", "e", 1), event("b", "e", 3, **{field: "other"})])
    with pytest.raises(ContractError, match="ambiguous_event"):
        order_run([event("a", "e", 1), event("b", "e", 3, key="e-a")])


def test_arguments_validated_on_empty_input():
    with pytest.raises(TypeError, match="integer"):
        order_run([], min_support=True)
    with pytest.raises(ValueError, match="fdr_method"):
        order_run([], fdr_method="invalid")


def test_mapping_errors_are_redacted_even_for_excluded_ids():
    original = event("a", "e", 1).to_dict()
    with pytest.raises(ContractError, match="invalid_time_quality"):
        order_run([dict(original, time_quality={"unexpected": "value"})])
    with pytest.raises(ContractError, match="ambiguous_event_id"):
        order_run([original, dict(original, episode_id=None)])
    with pytest.raises(ContractError, match="ambiguous_event_id"):
        order_run([dict(original, time_quality={"kind": "batch"}), original])


def test_comparison_limit_rejects_whole_family_before_adjustment():
    records = paired(2, 1) + [event("c", "0", 4)]
    assert len(order_consistency(records, max_comparisons=4)) == 3
    with pytest.raises(ContractError, match="comparison_limit"):
        order_run(records, max_comparisons=3)
