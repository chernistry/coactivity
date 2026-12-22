"""Independent reference for the labeled count-margin experiment."""

from collections import Counter
from itertools import combinations, permutations
from math import log, sqrt

import numpy as np
import pytest

from coactivity.margins import margin_run
from coactivity.schema import ContractError


def records(actors, objects):
    return [
        dict(event_id=str(i), actor_id=actor, object_id=obj)
        for i, (actor, obj) in enumerate(zip(actors, objects))
    ]


def scalar_scores(actors, objects, metric):
    counts = {actor: Counter() for actor in sorted(set(actors))}
    for actor, obj in zip(actors, objects):
        counts[actor][obj] += 1
    columns = sorted(set(objects))
    weights = {obj: 1.0 for obj in columns}
    if metric == "tfidf_cosine":
        for obj in columns:
            prevalence = sum(obj in row for row in counts.values())
            weights[obj] += log((len(counts) + 1) / (1 + prevalence))
    scores = []
    for a, b in combinations(counts, 2):
        left = [counts[a][obj] * weights[obj] for obj in columns]
        right = [counts[b][obj] * weights[obj] for obj in columns]
        dot = sum(x * y for x, y in zip(left, right))
        scores.append(dot / sqrt(sum(x * x for x in left) * sum(y * y for y in right)))
    return scores


@pytest.mark.parametrize("metric", ["cosine", "tfidf_cosine"])
def test_all_labeled_assignments_match_scalar_cosines(metric):
    actors, objects = "aabbcc", "xxxyyz"
    inputs = records(actors, objects)
    run = margin_run(inputs, metric=metric)
    assert run == margin_run(reversed(inputs), metric=metric)
    assert run.actor_totals == (("a", 2), ("b", 2), ("c", 2))
    assert run.object_totals == (("x", 3), ("y", 2), ("z", 1))
    assert run.family_size == run.candidate_pairs == 3
    observed = scalar_scores(actors, objects, metric)
    null = np.array(
        [
            scalar_scores(actors, assignment, metric)
            for assignment in permutations(objects)
        ]
    )
    for i, pair in enumerate(run.pairs):
        assert pair.method == "exact" and pair.permutations == 720
        assert pair.statistic == pytest.approx(observed[i])
        assert pair.expected_null == pytest.approx(null[:, i].mean())
        hits = sum(score >= observed[i] - 1e-12 for score in null[:, i])
        assert pair.exceedances == hits and pair.pvalue == hits / 720
    ab, ac, bc = run.pairs
    assert ac.support == 0 and ac.pvalue == 1
    assert ab.support == 1 and ab.event_ids == ("0", "1", "2")
    assert ab.count_a == 2 and bc.evidence[0].object_id == "y"


def test_exact_is_weighted_by_slot_assignments_not_distinct_tables():
    # Two x slots among four. Four of six allocations split x evenly
    # between the actors. The three distinct count tables are not equiprobable.
    (pair,) = margin_run(records("aabb", "xyxy")).pairs
    assert pair.statistic == pytest.approx(1)
    assert pair.pvalue == 16 / 24
    assert pair.expected_null == pytest.approx(2 / 3)


def test_repeated_observation_missing_object_and_universal_item():
    events = records("aabcc", "xxxxx")
    events += [events[0], dict(actor_id="d", event_id="missing")]
    run = margin_run(events, actor_ids=["a", "b", "c", "d", "e"])
    assert run.object_totals == (("x", 5),)
    assert run.duplicate_count == run.n_missing_object == 1
    assert run.actor_totals[-2:] == (("d", 0), ("e", 0))
    assert run.candidate_pairs == 10 and run.family_size == 3
    for pair in run.pairs:
        if pair.status == "tested":
            assert pair.pvalue == pair.qvalue == 1
        else:
            assert pair.statistic is pair.pvalue is pair.qvalue is None
            assert "zero_actor_total" in pair.warnings


def test_plus_one_and_adjust_full_family_before_reporting_a_single_pair():
    actors, objects = "aaaabbbbcccc", "abcdabcdwxyz"
    run = margin_run(
        records(actors, objects), random_state=14, permutations=79, fdr_method="bh"
    )
    ab, ac, bc = run.pairs
    rng = np.random.Generator(np.random.PCG64(14))
    # All records are already ordered by actor and object, so we can use
    # the same random permutations on strings and score without matrices.
    scores = [
        scalar_scores(actors, rng.permutation(list(objects)), "tfidf_cosine")[0]
        for _ in range(79)
    ]
    hits = sum(score >= 1 - 1e-12 for score in scores)
    assert ab.method == "monte_carlo" and ab.random_state == 14
    assert ab.exceedances == hits and ab.pvalue == (hits + 1) / 80
    assert ab.qvalue == min(1.0, 3 * ab.pvalue)
    assert ac.qvalue == bc.qvalue == 1


def test_empty_bounds_and_ambiguous_projection():
    events = records("ab", "xy")
    assert margin_run([]).pairs == ()
    assert margin_run([], actor_ids=["a", "b"]).family_size == 0
    with pytest.raises(ContractError, match="multi_object"):
        margin_run([dict(events[0], object_ids=["x", "z"])])
    with pytest.raises(ContractError, match="ambiguous"):
        margin_run(events + [dict(events[0], object_id="y")])
    with pytest.raises(ContractError, match="outside"):
        margin_run(events, actor_ids=["a"])
    with pytest.raises(ContractError, match="duplicate_actor"):
        margin_run([], actor_ids=["a", "a"])
    with pytest.raises(ContractError, match="workspace"):
        margin_run(events, max_cells=3)
    with pytest.raises(ContractError, match="workspace"):
        margin_run([], actor_ids=["a", "b", "c"], max_pairs=2)
    with pytest.raises(ContractError, match="require_one"):
        margin_run(events + [dict(events[0], layer="other")])
