"""Experimental small-graph estimators with abstention."""

from __future__ import annotations

from collections.abc import Hashable
import networkx as nx


def guarded_partition(graph: nx.Graph) -> dict[Hashable, int] | None:
    """Fit connected groups in a small weighted graph or return None.

    This opt-in block model requires finite positive edge strengths in a
    simple undirected graph. It may drop a weaker weight mode and abstains
    on weak evidence, poor fit or excessive triangle closure. Unsupported
    vertices are singletons when a partition is issued. The graph is
    unchanged. A refusal to partition does not rule out real structure.
    A graph that only links nearby points can be split without real groups.

    Use on small graphs. Dense spectral steps require quadratic memory
    and cubic time. Keep insertion order, the unit of the weights and
    solver versions fixed: with tied weights another unit can give other
    groups. Group numbers are local, without causal or confidence
    guarantees.
    """
    from ._blocks import partition

    return partition(graph)


def repeated_partition(graphs) -> dict[Hashable, int] | None:
    """Estimate a stable partition from four to ten aligned observations.

    Each observation is a simple undirected graph with the same node set
    and positive finite weights. Supply complete, equally exposed samples
    of a stable process. An absent edge counts as an observed zero. Sampling
    gaps, duplicates and nested cumulative windows violate this assumption.

    The estimator counts retained edges over observations and can abstain
    on unstable or poorly fitting data. Only eight independent observations
    were evaluated in the synthetic benchmark. Keep node order and solver
    versions fixed for reproducibility. Use for small graphs only.
    """
    from ._repeated import partition

    return partition(graphs).labels
