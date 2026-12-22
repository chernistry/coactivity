"""Budget failures must occur before sampling or allocating dense score tables."""

from datetime import datetime, timedelta, timezone

import pytest

from coactivity import latency, margins, recurrence
from coactivity.schema import ContractError


def _events():
    starts = {str(i): datetime(2026, 1, i + 1, tzinfo=timezone.utc) for i in range(2)}
    rows = [
        dict(
            event_id=f"{actor}-{episode}",
            episode_id=episode,
            actor_id=actor,
            object_id=episode,
            event_time=stamp + timedelta(seconds=delay),
            time_quality={"kind": "event"},
        )
        for episode, stamp in starts.items()
        for delay, actor in enumerate("abc")
    ]
    return rows, starts


@pytest.mark.parametrize(
    "name, value",
    [
        ("permutations", 100_001),
        ("exact_limit", 40_321),
        ("exact_limit", 10**100),
        ("max_null_work", 50_000_001),
        ("max_null_work", False),
    ],
)
def test_hard_caps_checked_before_consuming_inputs(name, value):
    for function, args in [
        (latency.conditional_latency_run, ([], {})),
        (margins.margin_run, ([],)),
        (recurrence.group_recurrence, ([], [])),
    ]:
        with pytest.raises(ContractError, match=name):
            function(*args, **{name: value})


def test_whole_reference_budget_preflight(monkeypatch):
    rows, starts = _events()

    def forbidden(*args, **kwargs):
        pytest.fail("started a reference that exceeded its budget")

    # Three pairs, two episodes, each with 2! assignments.
    assert (
        latency.conditional_latency_run(rows, starts, max_null_work=12).family_size == 3
    )
    monkeypatch.setattr(latency, "_assignments", forbidden)
    with pytest.raises(ContractError, match="null_work"):
        latency.conditional_latency_run(rows, starts, max_null_work=11)
    with pytest.raises(ContractError, match="null_work"):
        latency.conditional_latency_run(
            rows, starts, max_null_work=11, exact_limit=0, permutations=2
        )

    # Per draw, six slots + six cells + eighteen dot-product terms.
    assert margins.margin_run(rows, max_null_work=30 * 720).family_size == 3
    monkeypatch.setattr(margins, "_scores", forbidden)
    with pytest.raises(ContractError, match="null_work"):
        margins.margin_run(rows, max_null_work=30 * 720 - 1)
    with pytest.raises(ContractError, match="null_work"):
        margins.margin_run(rows, exact_limit=0, permutations=2, max_null_work=59)

    # The attempted proposals cost work even if no assignment is accepted.
    kwargs = dict(design="prespecified", max_attempts=10, permutations=2, exact_limit=0)
    group = [("a", "b")]
    recurrence.group_recurrence(rows, group, max_null_work=68, **kwargs)
    monkeypatch.setattr(recurrence, "_reference", forbidden)
    with pytest.raises(ContractError, match="null_work"):
        recurrence.group_recurrence(rows, group, max_null_work=67, **kwargs)
    with pytest.raises(ContractError, match="null_work"):
        recurrence.group_recurrence(
            rows, group, design="prespecified", max_null_work=7199
        )
    with pytest.raises(ContractError, match="max_attempts"):
        recurrence.group_recurrence(rows, group, max_attempts=100_001)


def test_many_singleton_strata_do_not_recurse_per_stratum():
    starts = {str(i): datetime(2026, 1, 1, tzinfo=timezone.utc) for i in range(1500)}
    rows = [
        dict(
            event_id=f"{actor}-{episode}",
            episode_id=episode,
            actor_id=actor,
            event_time=stamp + timedelta(seconds=delay),
            time_quality={"kind": "event"},
        )
        for episode, stamp in starts.items()
        for delay, actor in enumerate("ab")
    ]
    run = latency.conditional_latency_run(
        rows, starts, strata={key: key for key in starts}
    )
    (pair,) = run.pairs
    assert pair.method == "exact" and pair.permutations == 1 and pair.pvalue == 1
