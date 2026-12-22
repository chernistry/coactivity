"""Paired synthetic broadcast and relay-clock timing controls."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from random import Random

import pytest

from coactivity.exposure import compare_exposure
from coactivity.provenance import verify_record
from coactivity.schema import (
    AccessTier,
    ClaimCeiling,
    ContractError,
    Event,
    EvidenceResult,
    TimeQuality,
)

START = datetime(2025, 1, 1, tzinfo=timezone.utc)
TRAIN = tuple(f"e{i}" for i in range(5))
TEST = tuple(f"e{i}" for i in range(5, 10))


def _episode(i, delay, response):
    rows = []
    for actor, delta in (("broadcast", 0), ("relay", delay), ("worker", response)):
        t = START + timedelta(seconds=i * 100 + delta)
        rows.append(
            Event(
                event_id=f"{i}-{actor}",
                actor_id=actor,
                episode_id=f"e{i}",
                event_type="response" if actor == "worker" else "exposure",
                target_id=None if actor == "worker" else "worker",
                event_time=t,
                observed_time=t,
                time_quality=TimeQuality("event", 1),
                provenance_id="simulation",
            )
        )
    return rows


def _fixture(planted=False):
    return [
        row
        for i, delay in enumerate((1, 2, 3, 4, 5, 1, 2, 3, 4, 5))
        for row in _episode(i, delay, delay + 7 if planted else 10)
    ]


def _run(events, **changes):
    params = dict(
        trigger_actor="broadcast",
        relay_actor="relay",
        response_actor="worker",
        train_episodes=TRAIN,
        holdout_episodes=TEST,
    )
    params.update(changes)
    return compare_exposure(events, **params)


@pytest.mark.parametrize("planted", [False, True])
def test_paired_holdout_against_manually_calculated_errors(planted):
    rows = _fixture(planted)
    run = _run(rows)
    assert run.status == "compared"
    assert run.training_support == run.holdout_support == 5
    result = run.comparison
    assert result.trigger_delay_us == 10_000_000
    assert result.relay_delay_us == 7_000_000
    assert (result.trigger_mae_seconds, result.relay_mae_seconds) == (
        (1.2, 0) if planted else (0, 1.2)
    )
    assert result.gain_seconds == (1.2 if planted else -1.2)
    expected = (1, 1.5) if planted else (-1.5, -1)
    assert result.leave_one_out_gain_range_seconds == expected
    assert tuple(r.episode_id for r in result.losses) == TEST
    assert run.evidence.effect_size == result.gain_seconds
    assert run.evidence.claim_ceiling == ClaimCeiling.ALIGNMENT
    assert run.evidence.capability_id == "CAP-DIFFUSION"
    assert (
        run.evidence.p_value
        is run.evidence.q_value
        is run.evidence.confidence_interval
        is None
    )
    assert all(a["test_status"] == "not_tested" for a in run.evidence.alternatives)
    assert run.evidence.support.episodes == 5 and run.evidence.support.events == 15
    assert run.evidence.provenance_ids == (run.snapshot.provenance_id,)
    assert verify_record(
        run.snapshot,
        parameters={},
        inputs=[],
        output=sorted(rows, key=lambda e: e.event_id),
    )
    assert EvidenceResult.from_dict(run.evidence.to_dict()) == run.evidence
    assert (
        _run(
            reversed(rows),
            train_episodes=reversed(TRAIN),
            holdout_episodes=reversed(TEST),
        )
        == run
    )


def test_independent_broadcast_response_jitter_with_consistently_earlier_relay():
    rng = Random(491)
    rows = [
        e
        for i in range(160)
        for e in _episode(i, rng.randint(1, 15), rng.randint(18, 22))
    ]
    run = _run(
        rows,
        train_episodes=[f"e{i}" for i in range(80)],
        holdout_episodes=[f"e{i}" for i in range(80, 160)],
    )
    assert run.comparison.gain_seconds < 0
    assert run.comparison.leave_one_out_gain_range_seconds[1] < 0


def test_no_holdout_refitting_and_no_automatic_preference_on_ties():
    rows = _fixture()
    changed = rows[:15] + [e for i in range(5, 10) for e in _episode(i, 3, 30)]
    run = _run(changed)
    assert run.comparison.trigger_delay_us == 10_000_000
    assert run.comparison.relay_delay_us == 7_000_000
    assert run.comparison.trigger_mae_seconds == run.comparison.relay_mae_seconds == 20
    assert run.comparison.gain_seconds == 0
    assert run.snapshot.provenance_id != _run(rows).snapshot.provenance_id


def test_abstains_on_missing_duplicate_or_overlapping_episodes():
    rows = _fixture()
    cases = [
        (rows[:-1], "missing_episode_role"),
        (rows + [rows[1]], "duplicate_event_id"),
        (rows + [replace(rows[1], event_id="retry")], "duplicate_episode_role"),
        ([replace(rows[0], episode_id=None)] + rows[1:], "unassigned_event"),
        (
            [replace(rows[0], target_id="other")] + rows[1:],
            "unverified_exposure_target",
        ),
        (
            [replace(rows[0], event_type="sent")] + rows[1:],
            "unverified_exposure_target",
        ),
        (
            [replace(rows[0], time_quality=TimeQuality("inferred", 1))] + rows[1:],
            "unusable_event_clock",
        ),
        (
            [replace(rows[0], event_time=None, time_quality=TimeQuality("unknown"))]
            + rows[1:],
            "unusable_event_clock",
        ),
        (
            [replace(rows[0], time_quality=TimeQuality("event", 1000))] + rows[1:],
            "unresolved_clock_order",
        ),
        (
            [replace(rows[0], observed_time=rows[2].event_time)] + rows[1:],
            "exposure_observed_too_late",
        ),
        (
            rows[:2] + [replace(rows[2], observed_time=rows[3].event_time)] + rows[3:],
            "overlapping_episodes",
        ),
    ]
    for data, issue in cases:
        run = _run(data, min_train=2, min_holdout=2)
        assert run.status == "abstained" and issue in run.issues
        assert run.comparison is run.evidence.effect_size is None
        assert run.evidence.claim_ceiling == ClaimCeiling.NONE


def test_insufficient_support_and_temporal_leakage():
    rows = _fixture()
    for options in ({"min_train": 6}, {"min_holdout": 6}):
        run = _run(rows, **options)
        assert run.issues == ("insufficient_support",) and run.comparison is None
    run = _run(rows, train_episodes=TEST, holdout_episodes=TRAIN)
    assert "training_not_available_before_holdout" in run.issues
    assert run.comparison is None
    empty = _run([])
    assert empty.holdout_support == empty.training_support == 0
    assert empty.status == "abstained" and not empty.evidence.event_ids


def test_tier_scope_and_unrecognized_rows():
    rows = _fixture()
    high = AccessTier.AUTHORIZED_FIRST_PARTY
    restricted = [replace(rows[0], access_tier=high)] + rows[1:]
    with pytest.raises(ContractError, match="access_denied"):
        _run(restricted)
    run = _run(restricted, max_access=high)
    assert run.snapshot.access_tier == run.evidence.access_tier == high
    with pytest.raises(ContractError, match="namespace"):
        _run([replace(rows[0], namespace="elsewhere")] + rows[1:])
    with pytest.raises(ContractError, match="undeclared"):
        _run(rows + _episode(20, 1, 2))
    with pytest.raises(ContractError, match="normalized"):
        _run([rows[0].to_dict()])


@pytest.mark.parametrize(
    "changes",
    [
        dict(train_episodes=TRAIN + TEST),
        dict(holdout_episodes=TEST + TEST),
        dict(train_episodes=[]),
        dict(holdout_episodes="episode"),
        dict(min_train=True),
        dict(min_holdout=1),
        dict(train_episodes=(str(i) for i in range(4097))),
        dict(trigger_actor="relay"),
    ],
)
def test_design_errors_before_reading_events(changes):
    def forbidden():
        pytest.fail("read events before validating the design")
        yield

    with pytest.raises(ContractError):
        _run(forbidden(), **changes)


def test_conditional_broadcast_assignment_and_fixed_relay_slots():
    from coactivity.exposure import relay_timing_test

    options = dict(
        trigger_actor="broadcast",
        relay_actor="relay",
        response_actor="worker",
        train_episodes=TRAIN,
        holdout_episodes=TEST,
        strata=dict.fromkeys(TEST, "day"),
    )
    assert relay_timing_test(_fixture(), **options).evidence.p_value == 1
    planted = relay_timing_test(_fixture(True), **options)
    assert planted.evidence.p_value == 1 / 120
    assert planted.evidence.null_model.parameters["exceedances"] == 1
    assert (
        relay_timing_test(
            _fixture(True), **dict(options, strata={k: k for k in TEST})
        ).evidence.p_value
        == 1
    )
    sampled = relay_timing_test(
        _fixture(True), **options, exact_limit=0, permutations=99, random_state=37
    )
    assert (
        sampled.evidence.p_value
        == (1 + sampled.evidence.null_model.parameters["exceedances"]) / 100
    )
    assert sampled == relay_timing_test(
        reversed(_fixture(True)),
        **options,
        exact_limit=0,
        permutations=99,
        random_state=37,
    )
    assert relay_timing_test(_fixture()[:-1], **options).evidence.p_value is None
    with pytest.raises(ContractError, match="inadmissible"):
        relay_timing_test(
            _fixture()[:15] + _episode(5, 1, 3) + _fixture()[18:], **options
        )
