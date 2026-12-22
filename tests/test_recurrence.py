"""Oracles enumerate simple incidence tables, independent of labeled slots."""

from collections import Counter
from itertools import combinations, product

import pytest

from coactivity.recurrence import (
    group_f1,
    group_jaccard,
    group_recurrence,
    precision_at_budget,
)
from coactivity.schema import ContractError


def rows(*episodes):
    return [
        dict(event_id=f"{actor}-{i}", actor_id=actor, episode_id=str(i))
        for i, members in enumerate(episodes)
        for actor in members
    ]


def test_simple_incidence_uniformity_against_all_binary_tables():
    # Every actor covers exactly two of four two-member episodes.
    inputs = rows("ab", "ab", "cd", "cd")
    groups = [("a", "b"), ("c", "d"), ("a", "d")]
    tables = [
        table
        for table in product(combinations("abcd", 2), repeat=4)
        if Counter(a for episode in table for a in episode) == dict.fromkeys("abcd", 2)
    ]
    run = group_recurrence(inputs, groups, design="prespecified")
    assert run.method == "exact"
    assert run.attempts == 40320
    # Two slots in each of four episodes, two occurrences of each actor.
    assert run.accepted == len(tables) * 2**8
    assert run.family_size == 3
    ab, ad, cd = run.groups
    counts = [table.count(("a", "b")) for table in tables]
    assert ab.expected_null == pytest.approx(sum(counts) / len(tables))
    assert ab.pvalue == cd.pvalue == counts.count(2) / len(tables)
    assert ab.qvalue == pytest.approx(ab.pvalue * 3 * (1 + 1 / 2 + 1 / 3) / 2)
    assert ad.pvalue == 1 and ad.status == "insufficient_support"
    assert ab.event_ids == ("a-0", "b-0", "a-1", "b-1")
    assert run == group_recurrence(
        reversed(inputs), reversed(groups), design="prespecified"
    )


def test_universal_service_and_small_support_cannot_confirm():
    run = group_recurrence(
        rows("ab", "ab", "ac", "ad"),
        [("a", "b"), ("a", "b", "c"), ("a", "c"), ("a", "z")],
        design="prespecified",
    )
    assert run.groups[0].support == 2 and run.groups[0].expected_null == 2
    assert all(group.pvalue == group.qvalue == 1 for group in run.groups)
    assert run.family_size == 4


def test_repeated_group_with_independent_rejection_sampling_and_plus_one():
    inputs = rows("abc", "abc", "abc", "abc", *"defghijklmnopqrstuvwxyz")
    params = dict(
        design="holdout",
        held_out_partition="later",
        random_state=17,
        permutations=199,
        max_attempts=3000,
        exact_limit=0,
    )
    run = group_recurrence(inputs, [("a", "b", "c")], **params)
    assert run == group_recurrence(reversed(inputs), [("c", "b", "a")], **params)
    assert run.method == "monte_carlo" and run.accepted == 199
    assert 199 < run.attempts <= params["max_attempts"]
    (group,) = run.groups
    assert group.support == 4 and group.exceedances == 0
    assert group.pvalue == group.qvalue == 1 / 200


def test_exhaustion_reports_attempts_and_suppresses_partial_pvalues():
    run = group_recurrence(
        rows("ab", "ab"),
        [("a", "b")],
        design="prespecified",
        permutations=5,
        max_attempts=2,
        exact_limit=0,
    )
    assert run.method == "exhausted" and run.attempts == 2 and run.accepted <= 2
    assert run.family_size == 0
    (group,) = run.groups
    assert group.pvalue is group.qvalue is group.expected_null is None
    assert "accepted_draw_budget_not_reached" in group.warnings


def test_duplicate_records_and_missing_episodes_are_not_recurrences():
    inputs = rows("abc")
    inputs.extend(
        [
            inputs[0],
            dict(inputs[1], event_id="retry"),
            dict(inputs[2], event_id="other", episode_id=None),
        ]
    )
    run = group_recurrence(inputs, [("a", "b", "c")])
    assert run.duplicate_count == 2 and run.n_missing_episode == 1
    (group,) = run.groups
    assert group.support == 1 and group.status == "insufficient_support"
    assert group.pvalue is group.qvalue is None and "discovery_only" in group.warnings
    assert group_recurrence([], [("a", "b")], design="prespecified").family_size == 0


def test_invalid_groups_and_design():
    with pytest.raises(ContractError, match="distinct"):
        group_recurrence([], [("a", "a")])
    with pytest.raises(ContractError, match="duplicate_group"):
        group_recurrence([], [("a", "b"), ("b", "a")])
    with pytest.raises(ContractError, match="held_out_partition"):
        group_recurrence([], [("a", "b")], design="holdout")
    with pytest.raises(ContractError, match="invalid_recurrence_design"):
        group_recurrence([], [("a", "b")], design="posthoc")


def test_exact_review_budget_and_member_overlap_are_distinct():
    first, second, truth = ("a", "b", "c"), ("c", "d"), ("b", "c")
    assert group_jaccard(first, truth) == 2 / 3
    assert group_f1(first, truth) == 4 / 5
    assert precision_at_budget([first, first, second, truth], [truth], 2) == 0
    assert precision_at_budget([truth, second], [truth], 4) == 1 / 2
    assert precision_at_budget([], [truth], 2) is None
