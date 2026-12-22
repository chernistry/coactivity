"""Conditional delay tests with a separate small-orbit oracle."""

from datetime import datetime, timedelta, timezone
from itertools import permutations

import numpy as np
import pytest

from coactivity.latency import conditional_latency_run
from coactivity.order import order_consistency
from coactivity.schema import ContractError


def panel(left, right, precision=0):
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    anchors = {str(i): base + timedelta(hours=i) for i in range(len(left))}
    records = [
        dict(
            event_id=f"{episode}-{actor}",
            actor_id=actor,
            episode_id=episode,
            event_time=start + timedelta(milliseconds=delay),
            time_quality={"kind": "event", "precision_ms": precision},
        )
        for (episode, start), a, b in zip(anchors.items(), left, right)
        for actor, delay in (("a", a), ("b", b))
    ]
    return records, anchors


def score(left, right, precision=0):
    gaps = [a - b for a, b in zip(left, right) if abs(a - b) >= max(1, precision)]
    return abs(sum(1 if gap < 0 else -1 for gap in gaps)) if len(gaps) > 1 else 0


@pytest.mark.parametrize("precision", [0, 2])
def test_exact_label_assignments_with_duplicates_and_recomputed_ties(precision):
    left = [0, 2, 2, 5, 6]
    right = [1, 2, 5, 6, 6]
    run = conditional_latency_run(*panel(left, right, precision))
    (pair,) = run.pairs
    exact = [score(left, perm, precision) for perm in permutations(right)]
    observed = score(left, right, precision)
    assert pair.statistic == observed
    assert pair.method == "exact" and pair.permutations == 120
    assert pair.random_state is None
    assert pair.exceedances == sum(value >= observed for value in exact)
    assert pair.qvalue == pair.pvalue == pair.exceedances / len(exact)
    assert pair.expected_null == sum(exact) / 120


def test_fixed_speed_and_shared_schedule_are_hard_negatives():
    events, starts = panel([1] * 7, [5] * 7)
    (raw,) = order_consistency(events)
    (stable,) = conditional_latency_run(events, starts).pairs
    assert raw.pvalue == 1 / 64
    assert stable.pvalue == 1 and "constant_reference" in stable.warnings

    # The two components follow exactly the same known four-phase schedule.
    left = [0, 0, 10, 10, 20, 20, 30, 30]
    events, starts = panel(left, [v + 1 for v in left])
    (pooled,) = conditional_latency_run(events, starts).pairs
    strata = {str(i): str(i // 2) for i in range(8)}
    (blocked,) = conditional_latency_run(events, starts, strata=strata).pairs
    assert pooled.pvalue == 16 / 40320
    assert blocked.pvalue == 1 and blocked.permutations == 16
    assert blocked.stratum_sizes == (("0", 2), ("1", 2), ("2", 2), ("3", 2))


def test_precommitted_budget_reproduces_stratified_stream_and_positive_floor():
    left = [0, 2, 4, 6, 8, 10]
    right = [v + 1 for v in left]
    events, starts = panel(left, right)
    strata = {key: str(int(key) % 2) for key in starts}
    kwargs = dict(strata=strata, permutations=79, random_state=19, exact_limit=0)
    run = conditional_latency_run(events, starts, **kwargs)
    assert conditional_latency_run(reversed(events), starts, **kwargs) == run
    (pair,) = run.pairs
    assert pair.method == "monte_carlo" and pair.random_state == 19
    rng = np.random.Generator(np.random.PCG64(19))
    # Consecutive strata have disjoint actor delays; only a pair of
    # identities keeps all A arrivals first.
    count = 0
    for _ in range(79):
        even = rng.permutation([0, 2, 4])
        odd = rng.permutation([1, 3, 5])
        count += int(even.tolist() == [0, 2, 4] and odd.tolist() == [1, 3, 5])
    assert pair.exceedances == count and pair.pvalue == (count + 1) / 80
    (rare,) = conditional_latency_run(
        events, starts, permutations=9, random_state=7, exact_limit=0
    ).pairs
    assert rare.exceedances == 0 and rare.pvalue == 0.1


def test_ties_do_not_select_the_family():
    rows, starts = panel([0, 2, 4, 6, 8], [1, 3, 5, 7, 9])
    for row in rows.copy():
        if row["actor_id"] == "a":
            rows.append(dict(row, actor_id="c", event_id="c" + row["episode_id"]))
    result = conditional_latency_run(rows, starts)
    ab, ac, bc = result.pairs
    assert result.family_size == 3
    assert ab.qvalue == bc.qvalue == pytest.approx(3 * (1 + 0.5 + 1 / 3) / 240)
    assert ac.pvalue == 1 and ac.status == "uninformative" and ac.support == 0
    assert ac.n_ties == 5 and ac.statistic == 0
    assert conditional_latency_run(rows, starts, min_support=6).family_size == 0


def test_invalid_or_missing_controls_rejected():
    rows, starts = panel([0, 1], [1, 2])
    with pytest.raises(ContractError, match="missing_episode_start"):
        conditional_latency_run(rows, {})
    with pytest.raises(ContractError, match="stratum"):
        conditional_latency_run(rows, starts, strata={})
    with pytest.raises(ContractError, match="event_before"):
        conditional_latency_run(rows, {**starts, "0": starts["1"]})
    with pytest.raises(ValueError, match="permutations"):
        conditional_latency_run(rows, starts, permutations=0)
    with pytest.raises(TypeError, match="random_state"):
        conditional_latency_run(rows, starts, random_state=True)
    assert conditional_latency_run([], {}).pairs == ()


def test_controlled_reference_has_the_same_comparison_bound():
    with pytest.raises(ContractError, match="comparison_limit"):
        conditional_latency_run(*panel([0, 1], [1, 2]), max_comparisons=1)


def test_fully_observed_response_panel_and_variable_horizon():
    from coactivity.latency import complete_latency_run
    from coactivity.schema import Event
    from datetime import datetime, timedelta, timezone

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    starts = {str(i): start + timedelta(days=i) for i in range(6)}
    stops = {k: t + timedelta(seconds=10 + int(k) % 2) for k, t in starts.items()}
    rows = []
    for k, t in starts.items():
        for a, d in [("a", 1), ("b", 5)]:
            clock = t + timedelta(seconds=d)
            rows.append(
                Event(
                    k + a,
                    a,
                    clock,
                    clock,
                    "response",
                    episode_id=k,
                    time_quality={"kind": "event", "precision_ms": 0},
                )
            )

    def run(events):
        return complete_latency_run(
            events, starts, episode_stops=stops, actors=["a", "b"]
        )

    result = run(rows)
    assert result == run(reversed(rows))
    (item,) = result.run.pairs
    assert item.pvalue == 1 and item.permutations == 36
    with pytest.raises(ValueError, match="incomplete_response"):
        run(rows[:-1])
    stops["0"] = starts["0"] + timedelta(seconds=3)
    with pytest.raises(ValueError, match="outside_observation"):
        run(rows)
