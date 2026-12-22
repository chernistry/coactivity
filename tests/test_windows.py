"""Independent small matching oracle and synthetic fixed schedules."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import combinations, permutations

import pytest

from coactivity import windows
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


def _event(actor, second, *, us=0, key=None):
    return Event(
        key or f"{actor}-{second}-{us}",
        actor,
        START + timedelta(seconds=second, microseconds=us),
        START + timedelta(days=10),  # Shared collection batch. Never the matching time.
        "sample",
        time_quality=TimeQuality("event", 0),
        provenance_id="source-" + actor,
    )


def _run(rows, **options):
    params = dict(
        pairs=[("a", "b")],
        start=START,
        stop=START + timedelta(seconds=40),
        period_seconds=10,
        windows_seconds=[1],
        coverage_complete=True,
    )
    params.update(options)
    return windows.window_run(rows, **params)


def _oracle(a, b, width):
    # All subsets and bijections, without assuming the sorted matching rule.
    for size in range(min(len(a), len(b)), 0, -1):
        for x in combinations(a, size):
            for y in permutations(b, size):
                if all(abs(u - v) <= width for u, v in zip(x, y)):
                    return size
    return 0


@pytest.mark.parametrize(
    "a,b",
    [
        ((0, 9, 11, 37), (3, 10, 27)),
        ((0, 0, 1, 23), (1, 2, 39)),
        ((9, 19), (10, 20, 21, 34)),
        ((0,), (39,)),
    ],
)
def test_all_rotations_against_exhaustive_matching(a, b):
    rows = [
        _event(actor, value, key=f"{actor}-{i}")
        for actor, times in (("a", a), ("b", b))
        for i, value in enumerate(times)
    ]
    run = _run(rows, windows_seconds=[0, 1, 3, 11])
    for result, width in zip(run.results, [0, 1, 3, 11]):
        scores = [
            _oracle(a, [(v + shift) % 40 for v in b], width)
            for shift in (0, 10, 20, 30)
        ]
        assert result.estimate == scores[0]
        assert result.effect_size == scores[0] - sum(scores) / 4
        assert result.p_value == sum(s >= scores[0] for s in scores) / 4
        assert result.null_model.parameters["enumeration_size"] == 4
        assert result.null_model.parameters["expected_matches"] == sum(scores) / 4
        assert EvidenceResult.from_dict(result.to_dict()) == result


def test_regular_scheduler_is_an_exact_negative():
    rows = [
        _event(a, t + off) for t in range(0, 40, 10) for a, off in (("a", 5), ("b", 6))
    ]
    (result,) = _run(rows).results
    assert (result.estimate, result.effect_size) == (4, 0)
    assert result.p_value == result.q_value == 1
    assert result.null_model.parameters["exceedances"] == 4
    assert result.claim_ceiling == ClaimCeiling.ALIGNMENT


def test_planted_one_second_lag_and_by_over_full_family():
    rows = [_event(a, t + off) for t in (2, 72, 302) for a, off in (("a", 0), ("b", 1))]
    options = dict(
        stop=START + timedelta(seconds=2000),
        windows_seconds=[1, 0],
        pairs=[("c", "a"), ("b", "a")],
    )
    run = _run(rows, **options)
    assert run == _run(
        reversed(rows),
        **dict(options, pairs=[("a", "b"), ("a", "c")], windows_seconds=[0, 1]),
    )
    assert run.family_size == 4
    exact, delayed, missing0, missing1 = run.results
    assert (exact.estimate, exact.p_value, exact.q_value) == (0, 1, 1)
    assert (delayed.estimate, delayed.p_value) == (3, 1 / 200)
    assert delayed.q_value == pytest.approx(4 * (1 + 1 / 2 + 1 / 3 + 1 / 4) / 200)
    assert delayed.search_context.windows_tested == (0, 1)
    assert delayed.search_context.candidates_tested == 4
    assert delayed.search_context.correction == "by"
    assert delayed.support.events == len(delayed.event_ids) == 6
    for missing in (missing0, missing1):
        assert missing.p_value is missing.q_value is missing.estimate is None
        assert missing.claim_ceiling == ClaimCeiling.NONE
        assert "insufficient_support" in missing.warnings
    assert len({r.result_id for r in run.results}) == 4
    assert run.snapshot.provenance_id in delayed.provenance_ids
    assert verify_record(
        run.snapshot,
        parameters={},
        inputs=[],
        output=sorted(rows, key=lambda x: x.event_id),
    )


def test_elapsed_boundary_and_inclusive_microsecond_window():
    before = _event("a", 9, us=999999)
    after = _event("b", 10)
    offset = timezone(timedelta(hours=-4))
    after = replace(after, event_time=after.event_time.astimezone(offset))
    edge, matched = _run([before, after], windows_seconds=[0, 0.000001]).results
    assert (edge.estimate, matched.estimate) == (0, 1)
    assert matched.null_model.parameters["window_us"] == 1
    rows = [_event("a", 0), _event("b", 39), _event("b", 40)]
    run = _run(rows)
    assert run.results[0].estimate == 0  # No last-to-first wrap in the score.
    assert run.omissions == ((rows[-1].event_id, "outside_interval"),)


@pytest.mark.parametrize("kind", ["batch", "unknown", "inferred", None])
def test_omitted_clocks_abstain_only_for_affected_pairs(kind):
    rows = [_event(a, 0) for a in "abc"]
    bad = replace(_event("a", 2), time_quality=TimeQuality(kind or "unknown"))
    if kind is None:
        bad = replace(bad, event_time=None)
    run = _run(rows + [bad], pairs=[("a", "b"), ("b", "c")])
    assert run.omissions == ((bad.event_id, kind or "missing_event_time"),)
    omitted, complete = run.results
    assert omitted.p_value is omitted.q_value is None
    assert "incomplete_event_clocks" in omitted.warnings
    assert complete.p_value == 1 / 4
    assert complete.q_value == 3 / 4


def test_precision_and_coverage_cannot_be_inferred_from_nonempty_events():
    a = replace(_event("a", 0), time_quality=TimeQuality("event", 2))
    b = _event("b", 0)
    short, wide = _run([a, b], windows_seconds=[0.001, 0.002]).results
    assert short.p_value is None and "window_below_clock_precision" in short.warnings
    assert wide.p_value == 1 / 4
    unknown = replace(a, time_quality=TimeQuality("event"))
    run = _run([unknown, b])
    assert run.omissions == ((a.event_id, "unknown_precision"),)
    assert run.results[0].p_value is None
    run = _run([a, b], coverage_complete=False)
    assert run.results[0].estimate is None
    assert "incomplete_coverage" in run.results[0].warnings
    assert _run([]).results[0].p_value is None


def test_access_propagates_even_for_omissions_and_scope_must_be_unique():
    high = AccessTier.AUTHORIZED_FIRST_PARTY
    a, b = _event("a", 0), _event("b", 1)
    extra = replace(_event("other", 0), access_tier=high)
    with pytest.raises(ContractError, match="access_denied"):
        _run([a, b, extra])
    run = _run([a, b, extra], max_access=high)
    assert (
        run.access_tier
        == run.snapshot.access_tier
        == run.results[0].access_tier
        == high
    )
    assert run.omissions == ((extra.event_id, "undeclared_actor"),)
    for key in ("layer", "source_system", "namespace"):
        with pytest.raises(ContractError, match="one_namespace"):
            _run([a, replace(b, **{key: "another"})])
    with pytest.raises(ContractError, match="unique_event_ids"):
        _run([a, a, b])
    with pytest.raises(ContractError, match="normalized_events"):
        _run([a.to_dict()])


@pytest.mark.parametrize(
    "options",
    [
        dict(pairs=[("a", "b"), ("b", "a")]),
        dict(pairs=[("a", "a")]),
        dict(pairs=[]),
        dict(windows_seconds=[]),
        dict(windows_seconds=[0, 0.0]),
        dict(windows_seconds=[-1]),
        dict(windows_seconds=[float("nan")]),
        dict(windows_seconds=[True]),
        dict(windows_seconds=[1e-7]),
        dict(windows_seconds=range(101)),
        dict(stop=START + timedelta(seconds=41)),
        dict(stop=START + timedelta(seconds=10)),
        dict(period_seconds=True),
        dict(coverage_complete=1),
        dict(max_null_work=50_000_001),
    ],
)
def test_invalid_design_rejected_before_reading_events(options):
    def forbidden():
        pytest.fail("read input before checking design")
        yield

    with pytest.raises(ContractError):
        _run(forbidden(), **options)


def test_whole_family_work_bound_precedes_enumeration(monkeypatch):
    rows = [_event("a", 0), _event("b", 1)]
    assert _run(rows, windows_seconds=[1, 2], max_null_work=16).family_size == 2

    def forbidden(*args):
        pytest.fail("started enumeration over budget")

    monkeypatch.setattr(windows, "_orbit", forbidden)
    with pytest.raises(ContractError, match="null_work"):
        _run(rows, windows_seconds=[1, 2], max_null_work=15)


def test_regime_conditioning_and_full_sensitivity_curve():
    # Two predeclared service epochs. Both services start only in epoch two.
    rows = [_event(actor, i * 10) for actor in "ab" for i in range(32, 64)]
    opts = dict(stop=START + timedelta(seconds=640), windows_seconds=[0, 1])
    naive = _run(rows, **opts)
    controlled = _run(rows, **opts, regime_lengths=(32, 32))
    assert [r.p_value for r in naive.results] == [1 / 64] * 2
    assert [r.p_value for r in controlled.results] == [1, 1]
    assert windows.sensitivity(controlled)[0].conclusion == "unsupported"
    assert windows.sensitivity(naive)[0].conclusion == "stable"
    assert (
        windows.sensitivity(_run(rows, **opts, coverage_complete=False))[0].conclusion
        == "insufficient"
    )
    with pytest.raises(ContractError):
        _run(rows, **opts, regime_lengths=(32, 31))
    with pytest.raises(ContractError):
        windows.sensitivity(replace(controlled, results=controlled.results[:1]))


def test_stable_around_known_delay_and_scale_dependence():
    rows = [
        _event(actor, i * 10 + lag)
        for actor, lag in [("a", 0), ("b", 2)]
        for i in [0, 5, 28, 64, 123]
    ]
    opts = dict(stop=START + timedelta(seconds=2000))
    assert (
        windows.sensitivity(_run(rows, **opts, windows_seconds=[2, 3, 4]))[0].conclusion
        == "stable"
    )
    assert (
        windows.sensitivity(_run(rows, **opts, windows_seconds=[1, 2, 3]))[0].conclusion
        == "scale_dependent"
    )


def test_regimes_are_an_ordered_partition():
    with pytest.raises(ContractError, match="ordered_regimes"):
        _run([], stop=START + timedelta(seconds=50), regime_lengths={2, 3})
