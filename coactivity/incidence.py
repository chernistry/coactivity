"""Exact binary incidence tests and bounded discovery of complete blocks."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import islice
from math import comb
from typing import Optional

import numpy as np

from coactivity._reference import bounded_integer
from coactivity.core.stats_utils import by_fdr
from coactivity.ingest import InputLimitError
from coactivity.margins import _observations
from coactivity.provenance import content_hash
from coactivity.recurrence import _group, _membership
from coactivity.schema import (
    AccessTier,
    ContractError,
    NullModel,
    Record,
    SearchContext,
)


@dataclass(frozen=True)
class Block(Record):
    actors: tuple[str, ...]
    columns: tuple[str, ...]
    event_ids: tuple[str, ...]
    expected_support: float
    excess: float
    namespace: str
    access_tier: AccessTier
    snapshot_id: str
    null_model: NullModel
    search_context: SearchContext
    warnings: tuple[str, ...]
    pvalue: Optional[float] = None
    qvalue: Optional[float] = None


def _bounded(items, limit):
    values = tuple(islice(items, limit + 1))
    if len(values) > limit:
        raise InputLimitError("incidence_size_limit")
    return values


def _panel(events, unit):
    events = _bounded(events, 100_000)
    if unit == "episode":
        episodes, _, _, missing, _, scope = _membership(events)
        columns = {k: {a: (eid,) for a, eid in v.items()} for k, v in episodes.items()}
    elif unit == "object":
        links, _, missing, scope = _observations(events, None)
        columns = defaultdict(dict)
        for actor, mapping in links.items():
            for key, ids in mapping.items():
                columns[key][actor] = ids
    else:
        raise ContractError("invalid_incidence_unit")
    if missing:
        raise ContractError("incomplete_incidence_columns")
    if not columns:
        raise ContractError("empty_incidence")
    totals = Counter(a for row in columns.values() for a in row)
    if max(len(totals), len(columns)) > 32:
        raise InputLimitError("exact_incidence_dimension_limit")
    return columns, totals, scope


def _choices(target, other, size, remaining, spend):
    # Actors with equal residual degrees are interchangeable only within
    # their own class. Binomial multiplicities restore their distinct labels.
    bins = [
        (i, d, n)
        for i, row in enumerate((target, other))
        for d, n in sorted(Counter(row).items(), reverse=True)
    ]
    left = [0] * (len(bins) + 1)
    for j in reversed(range(len(bins))):
        left[j] = left[j + 1] + bins[j][2]
    next_rows = [[], []]

    def extend(j, need, weight, hits):
        spend(1)
        if j == len(bins):
            if not need:
                yield (tuple(next_rows[0]), tuple(next_rows[1]), weight, hits)
            return
        i, degree, n = bins[j]
        row = next_rows[i]
        start = len(row)
        minimum = n if degree == remaining else max(0, need - left[j + 1])
        for k in range(minimum, min(n, need) + 1):
            row.extend([degree] * (n - k))
            if degree > 1:
                row.extend([degree - 1] * k)
            yield from extend(
                j + 1, need - k, weight * comb(n, k), hits + (0 if i else k)
            )
            del row[start:]

    yield from extend(0, size, 1, 0)


def _counter(sizes, spend):
    @lru_cache(maxsize=20_000)
    def count(j, width, target, other):
        spend(1)
        if j == len(sizes):
            return (int(not target and not other),)
        histogram = [0] * (len(sizes) - j + 1)
        for a, b, weight, hits in _choices(
            target, other, sizes[j], len(sizes) - j, spend
        ):
            tail = count(j + 1, width, a, b)
            spend(len(tail))
            for n, multiplicity in enumerate(tail):
                histogram[n + int(hits == width)] += weight * multiplicity
        return tuple(histogram)

    return count


def _closed(columns, minimum, min_size, spend):
    # Every closed actor set is an intersection of column supports.
    pool = set()
    for key in sorted(columns):
        row = frozenset(columns[key])
        spend((len(pool) + 1) * len(row))
        updates = {row} | {old & row for old in pool}
        pool.update(s for s in updates if len(s) >= min_size)
        if len(pool) > 10_000:
            raise InputLimitError("dense_block_limit")
    for group in pool:
        spend(len(columns) * len(group))
        if sum(group.issubset(row) for row in columns.values()) >= minimum:
            yield tuple(sorted(group))


def _run(events, groups, unit, max_work, minimum, min_size):
    columns, totals, scope = _panel(events, unit)
    remaining = bounded_integer(max_work, "max_work", 20_000_000)

    def spend(amount):
        nonlocal remaining
        remaining -= amount
        if remaining < 0:
            raise InputLimitError("incidence_work_limit")

    discovery = groups is None
    if discovery:
        groups = sorted(_closed(columns, minimum, min_size, spend))
    else:
        groups = sorted(
            _group(_bounded(g, 32)) if not isinstance(g, (str, bytes)) else _group(g)
            for g in _bounded(groups, 10_000)
        )
        if not groups or len(set(groups)) != len(groups):
            raise ContractError("expected_unique_declared_groups")
        if any(not set(group).issubset(totals) for group in groups):
            raise ContractError("unknown_incidence_actor")
    sizes = tuple(sorted(map(len, columns.values()), reverse=True))
    distribution = _counter(sizes, spend)
    snapshot = content_hash([scope.namespace, scope.access_tier, unit, dict(columns)])
    context = SearchContext(
        "discovery" if discovery else "confirmation",
        features_tested=("shared_" + unit + "_count",),
        candidates_tested=len(groups),
        correction="none" if discovery else "by",
    )
    results = []
    for group in groups:
        spend(len(group) * len(columns))
        members = set(group)
        matches = tuple(
            sorted(k for k, row in columns.items() if members.issubset(row))
        )
        target = tuple(sorted((totals[a] for a in group), reverse=True))
        other = tuple(
            sorted((d for a, d in totals.items() if a not in members), reverse=True)
        )
        hist = distribution(0, len(group), target, other)
        total = sum(hist)
        expected = sum(i * n for i, n in enumerate(hist)) / total
        excess = len(matches) - expected
        if discovery and excess <= 0:
            continue
        hits = sum(hist[len(matches) :])
        spend(sum(len(columns[k][a]) for k in matches for a in group))
        ids = tuple(sorted(e for k in matches for a in group for e in columns[k][a]))
        parameters = dict(
            unit=unit,
            column_sizes=sizes,
            actor_degrees=tuple(sorted(totals.items())),
            method="exact",
            enumeration_size=total,
            support_histogram=hist,
        )
        if not discovery:
            parameters.update(exceedances=hits)
        model = NullModel(
            "uniform_binary_margins",
            parameters,
            ("actor_degrees", "column_sizes"),
            (
                "unrestricted_binary_incidence",
                "fixed_population_and_observation_coverage",
            ),
        )
        warnings = (
            (
                "candidate_only",
                "selection_requires_fresh_evidence",
                "recovery_not_guaranteed",
            )
            if discovery
            else ("groups_fixed_before_evaluation",)
        )
        results.append(
            Block(
                group,
                matches,
                ids,
                expected,
                excess,
                scope.namespace,
                scope.access_tier,
                snapshot,
                model,
                context,
                warnings,
                None if discovery else hits / total,
            )
        )
    distribution.cache_clear()
    if discovery:
        return tuple(
            sorted(results, key=lambda r: (-r.excess, -len(r.actors), r.actors))
        )
    adjusted = by_fdr(np.array([r.pvalue for r in results]))
    return tuple(replace(r, qvalue=float(q)) for r, q in zip(results, adjusted))


def incidence_tests(events, groups, *, unit="episode", max_work=2_000_000):
    """Test every prespecified group against all simple tables with both margins fixed."""
    if groups is None:
        raise ContractError("declared_groups_required")
    return _run(events, groups, unit, max_work, None, None)


def dense_blocks(
    events, *, unit="object", min_support=2, min_size=3, max_work=2_000_000
):
    """Rank closed complete blocks by excess shared columns. No post-selection tests."""
    return _run(
        events,
        None,
        unit,
        max_work,
        bounded_integer(min_support, "min_support", 32, minimum=2),
        bounded_integer(min_size, "min_size", 32, minimum=2),
    )
