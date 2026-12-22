"""Synthetic checks against independent labeled-position permutations."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import permutations, product

import numpy as np
import pytest

from coactivity import motifs
from coactivity.interchange import _check_access
from coactivity.provenance import verify_record
from coactivity.schema import (
    AccessTier,
    ClaimCeiling,
    ContractError,
    Event,
    EvidenceResult,
    TimeQuality,
)


def _events(types, n=2):
    origin = datetime(2030, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        for j, t in enumerate(types):
            stamp = origin + timedelta(minutes=i, seconds=j)
            rows.append(
                Event(
                    f"{i}-{j}",
                    "queue",
                    stamp,
                    stamp,
                    t,
                    episode_id=str(i),
                    time_quality=TimeQuality("event", 1),
                    namespace="synthetic",
                )
            )
    return rows


def _run(rows, slots=("x", "x"), n=2, patterns=(("a", "b"),), **kw):
    args = dict(episode_slots={str(i): slots for i in range(n)}, coverage_complete=True)
    args.update(kw)
    return motifs.motif_run(rows, patterns, **args)


def test_exact_oracle_with_repeated_labels_and_labeled_multiplicity():
    events = _events("aba")
    run = _run(events, slots=("x",) * 3, patterns=(("a", "a"), ("a", "b")))
    assert run.method == "exact"
    for r in run.results:
        params = r.null_model.parameters
        needle = "".join(params["pattern"])
        values = [
            sum(needle in "".join(t) for t in trial)
            for trial in product(permutations("aba"), repeat=2)
        ]
        observed = 2 * int(needle in "aba")
        assert r.support.episodes == observed == r.estimate
        assert r.p_value == sum(v >= observed for v in values) / 36
        assert params["enumeration_size"] == 36
        assert r.effect_size == observed - sum(values) / 36
        assert EvidenceResult.from_dict(r.to_dict()) == r
    assert verify_record(run.snapshot, parameters={}, inputs=[], output=events)
    assert run.results[0].estimate == 0 and run.results[0].p_value == 1


def test_prespecified_workflow_negative_preserves_mandatory_transitions():
    rows = _events(("open", "assign", "verify", "save"), n=8)
    patterns = (("open", "assign"),)
    run = _run(rows, ("intake", "routing", "optional", "optional"), 8, patterns)
    (r,) = run.results
    assert r.support.episodes == 8 and r.support.events == 16
    assert r.p_value == r.q_value == 1
    assert r.effect_size == 0 and "constant_reference" in r.warnings
    assert r.null_model.parameters["enumeration_size"] == 256
    # Weakening a known workflow restriction can create spurious evidence.
    incorrect = _run(rows, ("x", "x", "y", "z"), 8, patterns)
    assert incorrect.results[0].p_value == 1 / 256
    assert incorrect.design_hash != run.design_hash


def test_family_covers_absent_and_unsupported_patterns_and_replay():
    patterns = (("a", "b"), ("b", "a"), ("b", "a", "b"))
    rows = _events("ab", 8)
    run = _run(rows, n=8, patterns=patterns)
    assert run == _run(reversed(rows), n=8, patterns=reversed(patterns))
    found, absent, unsupported = run.results
    assert run.family_size == found.search_context.candidates_tested == 3
    assert found.estimate == 8 and found.p_value == 1 / 256
    assert found.q_value == pytest.approx(3 * (1 + 1 / 2 + 1 / 3) / 256)
    assert absent.estimate == 0 and absent.p_value == 1
    assert unsupported.p_value is unsupported.q_value is unsupported.estimate is None
    assert "insufficient_opportunities" in unsupported.warnings
    assert found.claim_ceiling == ClaimCeiling.ALIGNMENT
    assert absent.claim_ceiling == ClaimCeiling.NONE


def test_one_witness_per_episode_and_never_crosses_boundary():
    rows = _events("abab")
    result = _run(rows, slots=("x", "y", "z", "w")).results[0]
    assert result.event_ids == ("0-0", "0-1", "1-0", "1-1")
    assert result.support.episodes == 2
    no_cross = _run(_events("ab"), patterns=(("b", "a"),)).results[0]
    assert no_cross.estimate == 0


def test_sampled_receipt_add_one_and_fixed_seed_oracle():
    rows = _events("ab", 6)
    kwargs = dict(n=6, permutations=199, exact_limit=0, random_state=23)
    run = _run(rows, **kwargs)
    assert run.method == "monte_carlo" and run == _run(rows[::-1], **kwargs)
    result = run.results[0]
    rng = np.random.Generator(np.random.PCG64(23))
    supports = [
        sum(int(rng.permutation(2)[0] == 0) for _ in range(6)) for _ in range(199)
    ]
    hits = supports.count(6)
    assert result.null_model.parameters["exceedances"] == hits
    assert result.p_value == (hits + 1) / 200 and result.deterministic_seed == 23
    assert result.null_model.parameters["expected_support"] == sum(supports) / 199
    assert EvidenceResult.from_dict(result.to_dict()) == result


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "unassigned",
        "coverage",
        "tie",
        "coarse",
        "batch",
        "inferred",
        "unknown",
        "unspecified",
    ],
)
def test_gaps_and_ambiguous_order_invalidate_the_panel(problem):
    rows = _events("abc", 3)
    bad = rows[1]
    if problem == "missing":
        rows.pop(1)
    elif problem == "unassigned":
        rows[1] = replace(bad, episode_id=None)
    elif problem == "tie":
        rows[1] = replace(bad, event_time=rows[0].event_time)
    elif problem == "coarse":
        rows[1] = replace(bad, time_quality=TimeQuality("event", 1000))
    elif problem == "unspecified":
        rows[1] = replace(bad, time_quality=TimeQuality("event"))
    elif problem != "coverage":
        rows[1] = replace(
            bad,
            time_quality=TimeQuality(problem),
            event_time=None if problem == "unknown" else bad.event_time,
        )
    run = _run(
        rows,
        ("x",) * 3,
        3,
        patterns=(("a", "c"),),
        coverage_complete=problem != "coverage",
    )
    assert run.issues and run.method == "not_tested"
    assert (
        run.results[0].p_value
        is run.results[0].q_value
        is run.results[0].estimate
        is None
    )
    assert run.results[0].claim_ceiling == ClaimCeiling.NONE
    assert not run.results[0].event_ids


def test_taint_survives_unassigned_event_and_scope_must_be_unique():
    rows = _events("ab")
    high = AccessTier.AUTHORIZED_FIRST_PARTY
    extra = replace(rows[0], event_id="gap", episode_id=None, access_tier=high)
    with pytest.raises(ContractError, match="access_denied"):
        _run(rows + [extra])
    run = _run(rows + [extra], max_access=high)
    for item in (run, *run.issues, *run.results):
        assert item.namespace == "synthetic" and item.access_tier == high
        with pytest.raises(ContractError, match="access_denied"):
            _check_access(item, AccessTier.PUBLIC)
    assert run.snapshot.access_tier == high
    with pytest.raises(ContractError, match="one_namespace"):
        _run(rows + [replace(extra, namespace="other")], max_access=high)
    with pytest.raises(ContractError, match="unique_event_ids"):
        _run(rows + rows)
    with pytest.raises(ContractError, match="undeclared"):
        _run(rows, n=1)


def test_work_budget_precedes_observed_scans_and_references(monkeypatch):
    rows = _events("ab")
    assert _run(rows, max_null_work=50).method == "exact"

    def forbidden(*args):
        pytest.fail("started a scan before checking the family budget")

    monkeypatch.setattr(motifs, "_score", forbidden)
    with pytest.raises(ContractError, match="null_work"):
        _run(rows, max_null_work=49)
    with pytest.raises(ContractError, match="null_work"):
        _run(rows, exact_limit=0, permutations=3, max_null_work=39)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(patterns=[]),
        dict(patterns=[("a",)]),
        dict(patterns=[("a", "b")] * 2),
        dict(patterns=[tuple("123456789")]),
        dict(episode_slots={"0": []}),
        dict(episode_slots={"0": {"x", "y"}}),
        dict(min_episodes=True),
        dict(exact_limit=40321),
        dict(permutations=100001),
        dict(coverage_complete=1),
    ],
)
def test_invalid_design_before_input(invalid):
    def forbidden():
        pytest.fail("read input before validating design")
        yield

    with pytest.raises(ContractError):
        _run(forbidden(), **invalid)
