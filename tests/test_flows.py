"""Explicit, fictional service and retail workflows only."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from coactivity.flows import project_flows
from coactivity.ingest import InputLimitError
from coactivity.process import ProcessLog
from coactivity.schema import (
    AccessTier,
    ContractError,
    Event,
    ObjectRelation,
    TimeQuality,
)


def event(day, tag, kind, actor, target=None, parents=()):
    key = f"{day}-{tag}"
    at = datetime(2032, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)
    return Event(
        key,
        actor,
        at,
        at,
        kind,
        target_id=target,
        parent_event_ids=parents,
        object_id="shared-promotion",
        episode_id=f"day-{day}",
        namespace="synthetic-flows",
        source_system="synthetic",
        layer="retail",
        provenance_id=f"receipt-{key}",
        time_quality=TimeQuality("event", 1),
    )


def route(day, origin="counter", destination="returns"):
    key = f"{origin}-{destination}"
    first = event(day, key, "referral", origin, destination)
    reward = event(
        day, key + "-reward", "reward", destination, parents=(first.event_id,)
    )
    return first, reward


def test_service_fan_in_and_out_with_parallel_parent_carriers_and_retry():
    left, reward = route(0, "desk", "pickup")
    others = (*route(0, "desk", "returns"), *route(0, "help", "pickup"))
    retry = event(0, "retry", "retry", "pickup", parents=(reward.event_id,))
    rel = ObjectRelation(
        "p",
        "event",
        left.event_id,
        "parent",
        "event",
        reward.event_id,
        "p-receipt",
        namespace=left.namespace,
    )
    rows = tuple(replace(e, layer="service") for e in (left, reward, retry, *others))
    run = project_flows(ProcessLog(rows, (rel,)))
    (episode,) = run.episodes
    assert run.layer == "service" and run.access_tier == AccessTier.PUBLIC
    assert episode.relation_ids == ("p",)
    assert dict(episode.fan_in)["pickup"] == dict(episode.fan_out)["desk"] == 2
    assert episode.retries == 1 and len(episode.rewarded) == 3
    assert all(r.status == "abstain_insufficient_support" for r in run.routes)
    assert run == project_flows(ProcessLog(tuple(reversed(rows)), (rel,)))
    # Either explicit carrier suffices.
    via_relation = tuple(
        replace(e, parent_event_ids=()) if e == rows[1] else e for e in rows
    )
    assert run == project_flows(ProcessLog(via_relation, (rel,)))


def test_reversal_does_not_add_review_support_and_retry_is_idempotent():
    rows = route(0) + route(1)
    reversal = event(1, "cancel", "reversal", "returns", parents=(rows[-1].event_id,))
    retry = event(1, "retry", "retry", "returns", parents=(reversal.event_id,))
    log = ProcessLog((*rows, reversal, retry))
    run = project_flows(log)
    (summary,) = run.routes
    assert summary.rewarded_episodes == ("day-0",)
    assert summary.reversed_episodes == ("day-1",)
    assert summary.status == "abstain_insufficient_support"
    duplicate = replace(reversal, event_id="other", provenance_id="other-proof")
    ambiguous = project_flows(ProcessLog(log.events + (duplicate,)))
    assert ambiguous.episodes[1].abstentions == ("ambiguous_reversal",)
    assert ambiguous.routes[0].status == "abstain_unresolved"


@pytest.mark.parametrize(
    "issue",
    [
        "missing_reward",
        "ambiguous_reward",
        "missing_receipt",
        "ambiguous_receipt",
        "missing_parent",
        "ambiguous_parent",
        "receipt_endpoint_mismatch",
        "ambiguous_referral",
    ],
)
def test_unresolved_receipts_block_a_route_even_with_two_other_rewards(issue):
    first, reward = route(2)
    bad = {
        "missing_reward": [first],
        "ambiguous_reward": [
            first,
            reward,
            replace(reward, event_id="r2", provenance_id="p2"),
        ],
        "missing_receipt": [first, replace(reward, provenance_id="local")],
        "ambiguous_receipt": [
            first,
            replace(reward, provenance_id=first.provenance_id),
        ],
        "missing_parent": [first, replace(reward, parent_event_ids=())],
        "ambiguous_parent": [
            first,
            replace(first, event_id="other", actor_id="help", provenance_id="p2"),
            replace(reward, parent_event_ids=(first.event_id, "other")),
        ],
        "receipt_endpoint_mismatch": [first, replace(reward, actor_id="other")],
        "ambiguous_referral": [
            first,
            reward,
            replace(first, event_id="other", provenance_id="p2"),
        ],
    }
    run = project_flows(ProcessLog((*route(0), *route(1), *bad[issue])))
    last = run.episodes[-1]
    assert issue in last.abstentions
    assert not last.rewarded and not last.reversed
    summary = next(r for r in run.routes if r.origin == "counter")
    assert summary.unresolved_episodes == ("day-2",)
    assert len(summary.rewarded_episodes) == 2
    assert summary.status == "abstain_unresolved"


def test_reject_invalid_actor_and_event_links():
    with pytest.raises(ContractError, match="self_referral"):
        project_flows(ProcessLog(route(0, "desk", "desk")))
    cycle = route(0, "a", "b") + route(0, "b", "c") + route(0, "c", "a")
    with pytest.raises(ContractError, match="referral_cycle"):
        project_flows(ProcessLog(cycle))
    first, reward = route(0)
    with pytest.raises(ContractError, match="invalid_flow_parent_type"):
        project_flows(ProcessLog((first, replace(reward, event_type="reversal"))))
    with pytest.raises(ContractError, match="cross_episode_flow"):
        project_flows(ProcessLog((first, replace(reward, episode_id="future"))))
    rel = ObjectRelation(
        "r",
        "event",
        first.event_id,
        "related",
        "event",
        reward.event_id,
        "p",
        namespace=first.namespace,
    )
    with pytest.raises(ContractError, match="unsupported_flow_relation"):
        project_flows(ProcessLog((first, reward), (rel,)))


@pytest.mark.parametrize(
    "changes",
    [
        {"namespace": "local"},
        {"access_tier": "authorized_first_party"},
        {"source_system": "local"},
        {"layer": "other"},
        {"episode_id": None},
    ],
)
def test_accept_only_explicit_public_synthetic_workflows(changes):
    with pytest.raises(
        ContractError, match="expected_public_synthetic_flow|invalid_flow_event"
    ):
        project_flows(ProcessLog(tuple(replace(e, **changes) for e in route(0))))


def test_bounds_include_inline_parent_references():
    log = ProcessLog(route(0))
    with pytest.raises(InputLimitError):
        project_flows(log, max_records=2)
    assert len(project_flows(log, max_records=3).routes) == 1
    for bad in (False, 1, 1.5):
        with pytest.raises(ContractError, match="invalid_flow_support"):
            project_flows(log, min_episodes=bad)
    with pytest.raises(ContractError, match="invalid_flow_limit"):
        project_flows(log, max_records=10_001)


def test_popular_coupon_and_planted_route_on_disjoint_held_out_days():
    def panel(start):
        events = []
        for day in range(start, start + 4):
            events.extend(route(day, "popular", f"till-{day}"))
            events.extend(route(day, "desk", "pickup"))
            # An ordinary recurring service rule can produce identical support.
            events.extend(route(day, "service", "standard"))
        return ProcessLog(tuple(events))

    train, later = panel(0), panel(7)
    assert max(e.observed_time for e in train.events) < min(
        e.event_time for e in later.events
    )
    for field in ("event_id", "episode_id", "provenance_id"):
        assert {getattr(e, field) for e in train.events}.isdisjoint(
            getattr(e, field) for e in later.events
        )
    run = project_flows(train, min_episodes=3)
    frozen = {
        (r.origin, r.destination) for r in run.routes if r.status == "human_review"
    }
    assert frozen == {("desk", "pickup"), ("service", "standard")}
    held = project_flows(later, min_episodes=3)
    support = {(r.origin, r.destination): len(r.rewarded_episodes) for r in held.routes}
    assert [support[key] for key in sorted(frozen)] == [4, 4]
    assert all(
        r.status == "abstain_insufficient_support"
        for r in held.routes
        if r.origin == "popular"
    )
    assert (
        held.review_boundary == "synthetic_human_review_only"
        and not held.action_authorized
    )
