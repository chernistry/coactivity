"""Blind partition candidates for the synthetic development comparison."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import cached_property

import networkx as nx
import numpy as np
from community import community_louvain

from coactivity.communities import (
    _SEEDS,
    _agreement_graph,
    _connected,
    _penalty,
    _refine,
    consensus_partition,
)

METHODS = (
    "connected_split",
    "component_fit",
    "best_modularity",
    "ensemble_medoid",
    "edge_consensus",
    "majority_components",
    "triangle_count",
    "cosine_overlap",
    "jaccard_overlap",
    "degree_discount",
    "weighted_overlap",
    "root_weights",
    "square_weights",
    "cap_weights",
    "balance_strength",
    "spectral_gap",
    "adaptive_louvain",
    "density_refit",
    "degree_refit",
    "consensus_refit",
)


def adjusted_rand(a, b):
    """Chance-corrected pair agreement, including degenerate partitions."""
    if a.keys() != b.keys():
        raise ValueError("Partitions must cover identical nodes")

    def pairs(values):
        return sum(n * (n - 1) // 2 for n in Counter(values).values())

    total = len(a) * (len(a) - 1) // 2
    ab = pairs((value, b[node]) for node, value in a.items())
    aa, bb = pairs(a.values()), pairs(b.values())
    den = total * (aa + bb) - 2 * aa * bb
    return 2 * (total * ab - aa * bb) / den if den else 1.0


def louvain(g, seed=42):
    if not g.number_of_edges():
        return dict.fromkeys(g, 0)
    return community_louvain.best_partition(g, weight="weight", random_state=seed)


def labels(groups):
    return {u: i for i, group in enumerate(groups) for u in group}


def spectral(g):
    """Regularized normalized adjacency, largest eigengap and farthest-first Lloyd."""
    adj = nx.to_numpy_array(g)
    scale = 1 / np.sqrt(adj.sum(axis=1) + adj.sum() / len(g))
    eigen, vectors = np.linalg.eigh(scale[:, None] * adj * scale)
    eigen = eigen[::-1]
    stop = min(len(g) - 1, math.isqrt(len(g)))
    k = 2 + int(np.argmax(eigen[1:stop] - eigen[2 : stop + 1]))
    x = vectors[:, -k:]
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    centers = [x[0]]
    for _ in range(1, k):
        closest = np.min([np.sum((x - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(x[np.argmax(closest)])
    for _ in range(30):
        old = np.asarray(centers)
        index = np.argmin([np.sum((x - c) ** 2, axis=1) for c in centers], axis=0)
        centers = [
            x[index == j].mean(axis=0) if j in index else centers[j] for j in range(k)
        ]
        if np.array_equal(centers, old):
            break
    return _connected(g, dict(zip(g, index)))


class Comparison:
    """Cache shared development computations within one graph only."""

    def __init__(self, graph):
        self.g = graph

    @cached_property
    def baseline(self):
        return louvain(self.g)

    @cached_property
    def ensemble(self):
        return [self.baseline] + [louvain(self.g, i) for i in _SEEDS[1:]]

    def transform(self, name):
        g = self.g
        out = nx.Graph()
        out.add_nodes_from(g)
        strength = dict(g.degree(weight="weight"))
        cap = np.quantile([w for _, _, w in g.edges(data="weight")], 0.9)
        neighbors = {u: set(g[u]) for u in g}
        for u, v, w in g.edges(data="weight"):
            common = neighbors[u] & neighbors[v]
            du, dv = len(neighbors[u]), len(neighbors[v])
            if name == "triangle_count":
                w *= 1 + len(common)
            elif name == "cosine_overlap":
                w *= 1 + 4 * len(common) / math.sqrt(du * dv)
            elif name == "jaccard_overlap":
                w *= 1 + 4 * len(common) / (du + dv - len(common))
            elif name == "degree_discount":
                w *= 1 + sum(1 / len(neighbors[j]) for j in common)
            elif name == "weighted_overlap":
                shared = sum(min(g[u][j]["weight"], g[v][j]["weight"]) for j in common)
                w *= 1 + 4 * shared / min(strength[u], strength[v])
            elif name == "root_weights":
                w = math.sqrt(w)
            elif name == "square_weights":
                w *= w
            elif name == "cap_weights":
                w = min(w, cap)
            elif name == "balance_strength":
                w /= math.sqrt(strength[u] * strength[v])
            else:
                raise ValueError(name)
            out.add_edge(u, v, weight=w)
        return out

    def evaluate(self, name):
        g = self.g
        if name == "baseline":
            return self.baseline
        if name == "connected_split":
            return _connected(g, self.baseline)
        if name == "component_fit":
            groups = defaultdict(list)
            for i, nodes in enumerate(nx.connected_components(g)):
                for u, j in louvain(g.subgraph(nodes)).items():
                    groups[i, j].append(u)
            return labels(groups.values())
        if name == "best_modularity":
            return max(self.ensemble, key=lambda p: community_louvain.modularity(p, g))
        if name == "ensemble_medoid":
            return max(
                self.ensemble,
                key=lambda p: sum(adjusted_rand(p, q) for q in self.ensemble),
            )
        if name == "edge_consensus":
            return louvain(_agreement_graph(g, self.ensemble))
        if name == "majority_components":
            majority = nx.Graph()
            majority.add_nodes_from(g)
            majority.add_edges_from(
                (u, v)
                for u, v in g.edges
                if sum(p[u] == p[v] for p in self.ensemble) >= 3
            )
            return labels(nx.connected_components(majority))
        if name == "spectral_gap":
            return spectral(g)
        if name == "adaptive_louvain":
            rate = _penalty(g, self.baseline, dict(g.degree(weight="weight")))
            if not rate:
                return self.baseline
            gamma = 2 * g.size(weight="weight") * rate
            return labels(
                nx.community.louvain_communities(g, seed=42, resolution=gamma)
            )
        if name == "density_refit":
            return _refine(g, self.baseline, dict.fromkeys(g, 1))
        if name == "degree_refit":
            return _refine(g, self.baseline, dict(g.degree(weight="weight")))
        if name == "consensus_refit":
            return consensus_partition(g)
        return louvain(self.transform(name))
