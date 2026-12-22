"""Independent sign enumeration and adversarial copy controls."""

from datetime import datetime, timedelta, timezone
from itertools import product

import pytest

from coactivity.order import order_run
from coactivity.replicates import replicate_order_run
from coactivity.schema import ContractError

START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def records(signs, copies=1):
    rows, mapping = [], {}
    for i, sign in enumerate(signs):
        for j in range(copies):
            eid = f"{i}-{j}"
            mapping[eid] = str(i)
            for name, delay in (("a", 1), ("b", 1 + sign)):
                rows.append(
                    dict(
                        episode_id=eid,
                        actor_id=name,
                        event_id=f"{eid}-{name}",
                        time_quality={"kind": "event", "precision_ms": 1},
                        event_time=START + timedelta(seconds=60 * i + delay),
                    )
                )
    return rows, mapping


def test_extra_exports_do_not_multiply_support():
    rows, mapping = records([1] * 3, 4)
    run = replicate_order_run(iter(rows), episode_units=mapping)
    assert (
        run.to_dict()
        == replicate_order_run(
            reversed(rows), episode_units=dict(reversed(list(mapping.items())))
        ).to_dict()
    )
    (pair,) = run.pairs
    assert (pair.observed_episodes, pair.support, pair.x) == (12, 3, 3)
    assert pair.pvalue == pair.qvalue == 1 / 4
    assert pair.null_model.parameters["n"] == 3
    assert pair.search_context.candidates_tested == 1
    assert "shared_unit" in pair.warnings
    assert sum(len(u.observations) for u in pair.evidence) == 12
    (unrelated,) = replicate_order_run(
        rows, episode_units={i: i for i in mapping}
    ).pairs
    assert unrelated.support == 12
    assert unrelated.pvalue == order_run(rows).pairs[0].pvalue == 2 / 4096


@pytest.mark.parametrize("n", range(1, 10))
def test_sign_enumeration_after_replication(n):
    for x in range(n + 1):
        rows, units = records([1] * x + [-1] * (n - x), 3)
        (pair,) = replicate_order_run(rows, episode_units=units, min_support=1).pairs
        counts = [sum(v) for v in product([0, 1], repeat=n)]
        assert (
            pair.pvalue == sum(abs(2 * k - n) >= abs(2 * x - n) for k in counts) / 2**n
        )
        assert pair.expected_null == pytest.approx(
            sum(max(k, n - k) for k in counts) / (n * 2**n)
        )
        assert pair.x == x


def test_disagreement_or_one_tie_withholds_the_entire_unit():
    rows, units = records([1, 1, -1, 0, 1])
    units.update({"1-0": "0", "2-0": "0", "4-0": "3"})
    (pair,) = replicate_order_run(rows, episode_units=units).pairs
    assert [g.decision for g in pair.evidence] == ["conflict", "unresolved"]
    assert pair.support == pair.family_size == 0
    assert pair.pvalue is pair.consistency is pair.qvalue is None
    assert pair.status == "no_eligible_units"
    assert {"tied_times", "conflicting_unit_order", "unresolved_unit_order"} <= set(
        pair.warnings
    )


def test_no_pair_is_created_across_distinct_episodes():
    rows, units = records([1], 2)
    assert not replicate_order_run([rows[0], rows[-1]], episode_units=units).pairs
    rows[1]["time_quality"] = {"kind": "batch"}
    rows[1]["access_tier"] = "authorized_first_party"
    run = replicate_order_run(rows, episode_units=units)
    assert run.n_unusable_time == 1
    (pair,) = run.pairs
    assert pair.access_tier == "authorized_first_party"
    assert pair.support == 1 and pair.pvalue is None
    assert "single_eligible_unit" in pair.warnings
    assert "batch_time_excluded" in pair.warnings


@pytest.mark.parametrize(
    "mapping",
    [
        None,
        [],
        {},
        {"0-0": " "},
        {"0-0": None},
        {"0-0": "a", "extra": "b"},
        {"0-0": "\ud800"},
        {1: "a"},
    ],
)
def test_unit_partition_must_be_total_and_valid(mapping):
    rows, _ = records([1])
    rows[1]["time_quality"] = {"kind": "unknown"}
    with pytest.raises(ContractError) as exc:
        replicate_order_run(rows, episode_units=mapping)
    assert "extra" not in str(exc.value)


def test_comparison_budget_precedes_grouping_and_scope_is_checked():
    rows, units = records([1], 5)
    with pytest.raises(ContractError, match="comparison_limit"):
        replicate_order_run(rows, episode_units=units, max_comparisons=4)
    rows[0]["source_system"] = "other"
    with pytest.raises(ContractError, match="one_namespace"):
        replicate_order_run(rows, episode_units=units)


def test_family_recomputed_after_abstention():
    rows, units = records([1] * 8, 2)
    for row in list(rows):
        if row["actor_id"] != "a":
            continue
        i, j = map(int, row["episode_id"].split("-"))
        # C is balanced versus A, but ties B in one copy of every unit.
        delay = (1 if j else 2) if i % 2 else -1
        rows.append(
            dict(
                row,
                actor_id="c",
                event_id=row["episode_id"] + "-c",
                event_time=row["event_time"] + timedelta(seconds=delay),
            )
        )
    ab, ac, bc = replicate_order_run(rows, episode_units=units, min_support=5).pairs
    assert ab.family_size == ac.family_size == bc.family_size == 2
    assert ab.qvalue == pytest.approx(ab.pvalue * 3)
    assert ac.pvalue == ac.qvalue == 1
    assert bc.support == 4 and bc.pvalue is bc.qvalue is None
