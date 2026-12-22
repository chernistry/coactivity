"""Bounded overlapping group trajectories across prespecified episode panels."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations, islice, permutations
from math import factorial
from typing import Optional

import networkx as nx

from coactivity._reference import InputScope, bounded_integer
from coactivity.experimental import group_evolution, role_summary, RoleSummary
from coactivity.ingest import InputLimitError
from coactivity.provenance import content_hash
from coactivity.schema import AccessTier, ContractError, Event, Record, _label


@dataclass(frozen=True)
class Community(Record):
    period: str
    members: tuple[str, ...]
    episode_count: int
    retained_after_deletion: int
    event_ids: tuple[str, ...]
    namespace: str
    access_tier: AccessTier


@dataclass(frozen=True)
class Evolution(Record):
    periods: tuple[str, ...]
    communities: tuple[Community, ...]
    transitions: tuple
    roles: tuple[tuple[str, tuple[RoleSummary, ...]], ...]
    strongest_cuts_after: tuple[str, ...]
    statistic: float
    pvalue: Optional[float]
    exceedances: Optional[int]
    enumeration_size: int
    min_episodes: int
    min_jaccard: float
    namespace: str
    access_tier: AccessTier
    snapshot_id: str
    warnings: tuple[str, ...]


def _scan(graphs, test):
    # Squared contrast of the two mean adjacency vectors, weighted by
    # n_left * n_right / n. Cache by unordered split, then scan every order.
    n = len(graphs)
    edges = sorted(set().union(*graphs))
    totals = Counter(pair for graph in graphs for pair in graph)
    scores = {}
    for mask in range(1, 2**n - 1):
        selected = [g for i, g in enumerate(graphs) if mask & (1 << i)]
        k = len(selected)
        counts = Counter(pair for g in selected for pair in g)
        scores[mask] = Fraction(
            sum((n * counts[p] - k * totals[p]) ** 2 for p in edges), n * k * (n - k)
        )

    def curve(order):
        mask = 0
        for i in order[:-1]:
            mask |= 1 << i
            yield scores[mask]

    observed = list(curve(range(n)))
    maximum = max(observed)
    cuts = tuple(i for i, x in enumerate(observed) if maximum and x == maximum)
    hits = (
        sum(max(curve(order)) >= maximum for order in permutations(range(n)))
        if test
        else None
    )
    return cuts, float(maximum), hits


def track_groups(
    periods,
    *,
    min_episodes=2,
    min_jaccard=0.5,
    exchangeable_periods=False,
    max_work=2_000_000,
):
    """Track maximal cliques of repeated co-membership in ordered event panels.

    Require externally defined, fully observed, nonoverlapping panels. With
    exchangeable_periods=True test a single global change by exact permutation.
    Per-community stability is leave-one-episode-out sensitivity only.
    """
    threshold = bounded_integer(min_episodes, "min_episodes", 256, minimum=2)
    budget = bounded_integer(max_work, "max_work", 20_000_000)
    if (
        not isinstance(periods, Mapping)
        or not 2 <= len(periods) <= 8
        or type(exchangeable_periods) is not bool
    ):
        raise ContractError("invalid_evolution_design")
    scope = InputScope("one_scope_required")
    panels = {}
    seen = set()
    all_episodes = set()
    previous = None
    for label, items in periods.items():
        _label(label, "period")
        rows = tuple(islice(items, 4097))
        if len(rows) > 4096:
            raise InputLimitError("panel_too_large")
        if not rows or any(
            not isinstance(e, Event)
            or not e.episode_id
            or e.time_quality.kind != "event"
            for e in rows
        ):
            raise ContractError("complete_panel_required")
        if previous is not None and min(e.event_time for e in rows) <= previous:
            raise ContractError("ordered_disjoint_periods_required")
        previous = max(e.event_time for e in rows)
        episodes = defaultdict(set)
        for e in rows:
            scope.include(e)
            if e.event_id in seen or e.episode_id in all_episodes:
                raise ContractError("reused_event_or_episode")
            seen.add(e.event_id)
            episodes[e.episode_id].add(e.actor_id)
        if len(episodes) < threshold:
            raise ContractError("insufficient_panel_episodes")
        if len(episodes) > 256 or len(set().union(*episodes.values())) > 14:
            raise InputLimitError("panel_dimension_limit")
        all_episodes.update(episodes)
        panels[label] = (tuple(sorted(rows, key=lambda e: e.event_id)), episodes)

    memberships = {}
    communities = []
    roles = []
    graphs = []
    for label, (rows, episodes) in panels.items():
        votes = [tuple(combinations(sorted(actors), 2)) for actors in episodes.values()]
        counts = Counter(p for vote in votes for p in vote)
        edges = {p for p, c in counts.items() if c >= threshold}
        graphs.append(edges)

        def cliques(drop):
            nonlocal budget
            budget -= 1 + len(edges)
            if budget < 0:
                raise InputLimitError("evolution_work_limit")
            graph = nx.Graph()
            graph.add_edges_from(sorted(edges - drop))
            return {tuple(sorted(group)) for group in nx.find_cliques(graph)}

        base = cliques(set())
        memberships[label] = sorted(base)
        retained = Counter()
        for vote in votes:
            lost = {p for p in vote if counts[p] == threshold}
            retained.update(cliques(lost) if lost else base)
        budget -= len(base) * len(rows)
        if budget < 0:
            raise InputLimitError("evolution_work_limit")
        for members in sorted(base):
            ids = tuple(e.event_id for e in rows if e.actor_id in members)
            communities.append(
                Community(
                    label,
                    members,
                    len(votes),
                    retained[members],
                    ids,
                    scope.namespace,
                    scope.access_tier,
                )
            )
        roles.append(
            (
                label,
                tuple(
                    replace(r, access_tier=scope.access_tier)
                    for r in role_summary(rows)
                ),
            )
        )
    n = len(graphs)
    budget -= (2**n - 2) * (n + len(set().union(*graphs)))
    if exchangeable_periods:
        budget -= factorial(n) * (n - 1)
    if budget < 1:
        raise InputLimitError("evolution_work_limit")
    transitions = group_evolution(
        memberships, min_jaccard=min_jaccard, max_comparisons=budget
    )
    labels = tuple(panels)
    cuts, score, hits = _scan(graphs, exchangeable_periods)
    size = factorial(len(labels)) if exchangeable_periods else 0
    snapshot = content_hash([(label, rows) for label, (rows, _) in panels.items()])
    return Evolution(
        labels,
        tuple(communities),
        transitions,
        tuple(roles),
        tuple(labels[i] for i in cuts),
        score,
        hits / size if size else None,
        hits,
        size,
        threshold,
        min_jaccard,
        scope.namespace,
        scope.access_tier,
        snapshot,
        (
            "membership_sensitivity_only",
            "no_local_transition_significance",
            "constant_coverage_required",
            "global_period_exchangeability_assumed" if size else "descriptive_only",
        ),
    )
