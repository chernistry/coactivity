from datetime import datetime, timedelta, timezone
from itertools import permutations
from dataclasses import replace
import pytest
from coactivity.evolution import track_groups
from coactivity.schema import ContractError, Event
from coactivity.ingest import InputLimitError


def period(day, *groups):
    t = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)
    return [
        Event(
            f"{day}-{j}-{a}",
            a,
            t + timedelta(seconds=60 * j + i),
            t + timedelta(hours=8),
            "sample",
            episode_id=f"{day}-{j}",
            time_quality={"kind": "event", "precision_ms": 0},
        )
        for j, g in enumerate(groups)
        for i, a in enumerate(g)
    ]


def test_split_and_merge_with_membership_perturbation_and_role_handovers():
    panels = {
        "before": period(1, *["abcd"] * 3),
        "split": period(2, "ab", "ab", "cd", "cd"),
        "merged": period(3, *["dcba"] * 3),
    }
    r = track_groups(panels)
    assert [t.kind for t in r.transitions] == ["split", "split", "merge", "merge"]
    assert [g.retained_after_deletion for g in r.communities] == [3, 2, 2, 3]
    assert r.roles[0][1][0].first_credit == 3 and r.roles[2][1][0].last_credit == 3
    assert r.pvalue is None and r.strongest_cuts_after == ("before", "split")
    assert r == track_groups({k: reversed(v) for k, v in panels.items()})
    assert track_groups(
        {"p": period(1, "ab", "ab", "bc", "bc"), "q": panels["split"]}
    ).communities[1].members == ("b", "c")


def test_exchangeable_periods_exact_oracle_and_taint():
    x = [0] * 4 + [1] * 4
    panels = {
        str(i): period(i, *(["ab", "ab"] if bit else ["a", "b"]))
        for i, bit in enumerate(x)
    }
    panels["7"][0] = replace(panels["7"][0], access_tier="authorized_first_party")
    r = track_groups(panels, exchangeable_periods=True)
    assert r.strongest_cuts_after == ("3",)
    assert r.exceedances == sum(len(set(row[:4])) == 1 for row in permutations(x))
    assert r.pvalue == 2 / 70
    assert all(g.access_tier == "authorized_first_party" for g in r.communities)
    assert all(
        v.access_tier == "authorized_first_party" for _, roles in r.roles for v in roles
    )
    no_change = track_groups(
        {str(i): period(i, "ab", "ab") for i in range(4)}, exchangeable_periods=True
    )
    assert no_change.pvalue == 1 and not no_change.strongest_cuts_after


def test_missing_clock_reuse_and_work_budget_fail_closed():
    a, b = period(1, "ab", "ab"), period(2, "bc", "bc")
    for bad in (
        a,
        [replace(b[0], episode_id=a[0].episode_id), *b[1:]],
        [replace(b[0], time_quality={"kind": "batch"}), *b[1:]],
    ):
        with pytest.raises(ContractError):
            track_groups(dict(a=a, b=bad))
    with pytest.raises(InputLimitError):
        track_groups(dict(a=a, b=b), max_work=1)


def test_scan_counts_against_budget():
    panels = {str(i): period(i, "a", "b") for i in range(8)}
    assert track_groups(panels, max_work=5000).pvalue is None
    with pytest.raises(InputLimitError):
        track_groups(panels, max_work=5000, exchangeable_periods=True)
