"""Validation of descriptive retail rankings and their explicit failure cases."""

from itertools import combinations
import json

import pytest

from examples import validate_discovery as exercise


@pytest.fixture(scope="module")
def report():
    return exercise.validate()


def test_exact_campaign_evidence_and_predeclared_recall(report):
    run, _ = exercise.discover(exercise.panel())
    expected = {
        (a, b, f"{day}-sale", f"offer-{day}")
        for day in (0, 7, 14, 21, 28, 35)
        for a, b in combinations(exercise.TEAM, 2)
    }
    actual = [
        (p.actor_a, p.actor_b, e.episode_id, e.object_id)
        for p in run.pairs
        for e in p.evidence
        if e.object_id.startswith("offer-")
    ]
    assert set(actual) == expected
    assert len(actual) == 60
    assert report["window_seconds"] == 30
    assert report["complete_recall_target"] == 0.99
    assert report["complete_recall_pass"]
    result = report["discovery"]
    assert result["retrieved_planted"] == result["planted_pairs"] == 10
    assert result["candidate_recall"] == 1


def test_budget_comparison_and_episode_support(report):
    result = report["discovery"]
    assert report["review_budget"] == 10
    assert result["all_candidate_pairs"] == 276
    assert {k: v["precision_at_k"] for k, v in result["rankings"].items()} == {
        "matches": 0.7,
        "rarity": 0.7,
        "repeat": 1.0,
    }
    assert result["group"] == {"size": 5, "jaccard": 1, "f1": 1}
    assert result["rankings"]["repeat"]["recurring_in_period"] == 10


def test_duplicates_and_order_do_not_add_support(report):
    original, _ = exercise.discover(exercise.panel())
    replay, count = exercise.discover(reversed(exercise.panel(copies=True)))
    assert count == report["stress"]["duplicates"]["duplicate_ids"] == 30
    assert replay == original
    assert exercise.nominate(replay) == exercise.nominate(original)


def test_time_loss_does_not_turn_shared_opening_into_recall(report):
    case = report["stress"]["missing_times"]
    assert case["excluded_times"] == 6
    assert case["all_candidate_pairs"] == 276
    assert case["candidate_recall"] == 0.6
    assert case["rankings"]["repeat"]["returned"] == 6
    assert case["rankings"]["repeat"]["precision_at_k"] == 0.6
    assert case["group"] == {"size": 4, "jaccard": 4 / 5, "f1": 8 / 9}


def test_schedule_controls_and_incomplete_coverage_failure(report):
    stress = report["stress"]
    for label in ("schedule", "one_off"):
        case = stress[label]
        assert case["candidate_recall"] is None
        assert case["rankings"]["repeat"]["returned"] == 0
        assert case["group"] == {"size": 0, "jaccard": None, "f1": None}
    assert stress["one_off"]["rankings"]["rarity"]["returned"] == 3
    incomplete = stress["schedule_gap"]
    assert incomplete["group"] == {"size": 23, "jaccard": 0, "f1": 0}
    assert incomplete["rankings"]["repeat"]["returned"] == 10
    assert incomplete["rankings"]["repeat"]["true_pairs"] == 0


def test_alternative_futures_are_disjoint_from_discovery(report):
    train = exercise.panel()
    for members, cadence in (
        (exercise.TEAM, 7),
        (exercise.TEAM, 9),
        (exercise.CHANGED, 7),
    ):
        future = exercise.panel(members, start=42, cadence=cadence)
        assert max(r["observed_time"] for r in train) < min(
            r["event_time"] for r in future
        )
        for key in ("episode_id", "event_id"):
            assert {r[key] for r in train}.isdisjoint(r[key] for r in future)
    future = report["held_out"]
    for label in ("stable", "nine_days"):
        assert future[label]["rankings"]["repeat"]["recurring_in_period"] == 10
    changed = future["changed_members"]
    # A fresh search finds the new campaign. Only three frozen edges still match.
    assert changed["candidate_recall"] == 1
    assert changed["rankings"]["repeat"]["precision_at_k"] == 0.3
    assert changed["rankings"]["repeat"]["recurring_in_period"] == 3
    assert changed["group"] == {"size": 5, "jaccard": 3 / 7, "f1": 0.6}


def test_deterministic_json_replay(report):
    assert json.loads(json.dumps(report, allow_nan=False)) == exercise.validate()
