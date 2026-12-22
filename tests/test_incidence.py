from collections import Counter, defaultdict
from itertools import product

import pytest

from coactivity.incidence import dense_blocks, incidence_tests
from coactivity.schema import ContractError
from coactivity.ingest import InputLimitError


def panel(*columns):
    return [
        dict(event_id=f"{j}-{a}", actor_id=a, object_id=str(j), episode_id=str(j))
        for j, group in enumerate(columns)
        for a in group
    ]


def test_all_small_binary_tables_including_triplets():
    # Independently visit all 3x3 binary tables with no empty margins.
    by_margin = defaultdict(list)
    for cells in product((0, 1), repeat=9):
        cols = tuple(
            "".join(a for a, bit in zip("abc", cells[i : i + 3]) if bit)
            for i in range(0, 9, 3)
        )
        degree = Counter("".join(cols))
        if all(cols) and len(degree) == 3:
            by_margin[tuple(degree[a] for a in "abc"), tuple(map(len, cols))].append(
                cols
            )
    for tables in by_margin.values():
        for r in incidence_tests(panel(*tables[0]), [("a", "b"), ("a", "b", "c")]):
            dist = Counter(sum(set(r.actors) <= set(col) for col in t) for t in tables)
            hist = tuple(dist[i] for i in range(4))
            assert r.null_model.parameters["support_histogram"] == hist
            assert r.pvalue == sum(hist[len(r.columns) :]) / len(tables)
            assert r.qvalue >= r.pvalue


def test_dense_rank_and_independent_recurrence():
    rows = panel(*(["abc"] * 4 + ["def"] * 4))
    groups = dense_blocks(rows)
    assert [g.actors for g in groups] == [tuple("abc"), tuple("def")]
    assert all(g.excess > 0 and g.pvalue is g.qvalue is None for g in groups)
    assert dense_blocks(reversed(rows)) == groups
    assert dense_blocks(panel("abcdef", "abcdef", "abcdef")) == ()
    assert dense_blocks(panel("abch", "abdh", "acdh", "bcdh")) == ()
    (fixed,) = incidence_tests(
        panel("ab", "ab", "ac", "ad"), [("a", "b")], unit="object"
    )
    assert fixed.pvalue == 1 and fixed.excess == 0
    (group,) = incidence_tests(rows, [tuple("abc")])
    assert group.pvalue < 0.01 and group.expected_support < 1
    assert len(group.event_ids) == 12


def test_access_duplicates_and_budgets():
    rows = panel("abc", "abc", "def", "def")
    rows[-1]["access_tier"] = "authorized_first_party"
    (a,) = incidence_tests(rows + [rows[0]], [("a", "b")])
    assert a.access_tier == "authorized_first_party" and len(a.event_ids) == 4
    with pytest.raises(InputLimitError):
        dense_blocks(rows, max_work=1)
    with pytest.raises(InputLimitError):
        incidence_tests(panel(*["ab"] * 33), [("a", "b")])
    for g in [None, [], ["ab"], [("a", "b"), ("b", "a")], [("a", "z")]]:
        with pytest.raises(ContractError):
            incidence_tests(rows, g)
    with pytest.raises(ContractError):
        incidence_tests(
            rows + [dict(rows[0], episode_id=None, event_id="x")], [("a", "b")]
        )
