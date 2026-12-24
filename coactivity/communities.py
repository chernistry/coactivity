"""Opt-in partitions for weighted undirected networks."""

from __future__ import annotations

import math
from collections import Counter
from numbers import Real
from typing import Hashable

import networkx as nx

_SEEDS = (42, 7, 19, 73, 101)


def _connected(graph, partition):
    internal = nx.Graph()
    internal.add_nodes_from(graph)
    internal.add_edges_from(
        (u, v) for u, v in graph.edges if partition[u] == partition[v]
    )
    return {
        node: i
        for i, component in enumerate(nx.connected_components(internal))
        for node in component
    }


def _agreement_graph(graph, ensemble):
    out = nx.Graph()
    out.add_nodes_from(graph)
    for u, v, weight in graph.edges(data="weight"):
        votes = sum(p[u] == p[v] for p in ensemble)
        out.add_edge(u, v, weight=weight * ((1 + votes) / (1 + len(ensemble))))
    return out


def _penalty(graph, partition, mass):
    """Logarithmic mean of within- and between-group weight per unit pair mass."""
    volumes = Counter()
    for node, group in partition.items():
        volumes[group] += mass[node]
    within = sum(m * m for m in volumes.values())
    outside = sum(volumes.values()) ** 2 - within
    within -= sum(m * m for m in mass.values())
    internal = external = 0.0
    for u, v, weight in graph.edges(data="weight"):
        if partition[u] == partition[v]:
            internal += weight
        else:
            external += weight
    if min(internal, external, within, outside) <= 0:
        return None
    a, b = 2 * internal / within, 2 * external / outside
    if a <= b or b == 0:
        return None
    gap = math.log1p((a - b) / b) if a < 2 * b else math.log(a) - math.log(b)
    return (a - b) / gap


def _refine(graph, initial, mass):
    """Move nodes to improve a fixed pairwise objective on the original edges."""
    rate = _penalty(graph, initial, mass)
    if rate is None:
        return _connected(graph, initial)
    volume = Counter()
    for node, group in initial.items():
        volume[group] += mass[node]
    partition = initial.copy()
    for _ in range(12):
        moved = False
        for u in graph:
            current = partition[u]
            volume[current] -= mass[u]
            # Include the current group first to retain it on ties.
            score = Counter({current: 0})
            for v, data in graph[u].items():
                score[partition[v]] += data["weight"]
            for group in score:
                score[group] -= rate * mass[u] * volume[group]
            choice = max(score, key=score.get)
            moved |= choice != current
            partition[u] = choice
            volume[choice] += mass[u]
        if not moved:
            break
    return _connected(graph, partition)


def _weighted_copy(graph):
    """Keep only topology and explicit strengths, as shares of the largest one.

    Twelve significant digits are kept. That drops the rounding error of a
    change of unit, which would otherwise decide ties.
    """
    if not isinstance(graph, nx.Graph) or graph.is_directed() or graph.is_multigraph():
        raise TypeError("Expected a simple undirected NetworkX graph")
    out = nx.Graph()
    out.add_nodes_from(graph)
    maximum = 0.0
    for u, v, value in graph.edges(data="weight"):
        if u == v:
            raise ValueError("Self-loops are unsupported")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Each edge needs a finite positive real weight")
        try:
            weight = float(value)
        except OverflowError as error:
            raise ValueError("Edge weight exceeds float range") from error
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Each edge needs a finite positive real weight")
        out.add_edge(u, v, weight=weight)
        maximum = max(maximum, weight)
    for _, _, data in out.edges(data=True):
        data["weight"] = float(f"{data['weight'] / maximum:.12g}")
        if data["weight"] / (1 + len(_SEEDS)) == 0:
            raise ValueError("Edge weight range is too wide for consensus")
    return out


def consensus_partition(graph: nx.Graph) -> dict[Hashable, int]:
    """Return connected groups from seeded Louvain consensus and density refinement.

    Supply a simple undirected NetworkX graph without self-loops and with a
    finite, strictly positive real `weight` on every edge. Larger means
    stronger. The graph is unchanged and isolates are singleton groups.
    Requires the `community` extra for graphs with edges.

    For reproducibility keep node and edge insertion order and library
    versions fixed: the same graph built in another order can give other
    groups. Weights are used as shares of the largest one, to twelve
    significant digits, so multiplying all of them by a constant keeps the
    result, apart from rounding at the twelfth digit. In 0.7.0 tied or
    integer weights could give other groups in another unit.

    Group numbers have no meaning across graphs. Even random graphs can yield
    groups. These labels carry no confidence or causal claim.
    """
    clean = _weighted_copy(graph)
    if clean.number_of_edges() == 0:
        return {node: i for i, node in enumerate(clean)}
    try:
        from community import community_louvain
    except ImportError as error:
        raise ImportError(
            "Install coactivity[community] to use consensus_partition"
        ) from error

    ensemble = [
        community_louvain.best_partition(clean, weight="weight", random_state=seed)
        for seed in _SEEDS
    ]
    initial = community_louvain.best_partition(
        _agreement_graph(clean, ensemble), weight="weight", random_state=42
    )
    return _refine(clean, initial, dict.fromkeys(clean, 1))
