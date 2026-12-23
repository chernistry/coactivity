from copy import deepcopy
from itertools import combinations, repeat
import networkx as nx
import numpy as np
import pytest
from coactivity.partitions import guarded_partition, repeated_partition


def weighted(g):
    nx.set_edge_attributes(g, 1.0, "weight")
    return g


def groups(labels):
    return {
        frozenset(x for x in labels if labels[x] == k) for k in set(labels.values())
    }


def test_exact_disconnected_and_isolates():
    g = weighted(nx.disjoint_union_all([nx.complete_graph(n) for n in [6, 12, 20]]))
    g.add_node("isolated")
    before = deepcopy(g)
    assert groups(guarded_partition(g)) == {
        frozenset(c) for c in nx.connected_components(g)
    }
    assert nx.utils.graphs_equal(before, g)


def test_strength_modes_scale():
    g = nx.complete_graph(24)
    for i, j in g.edges:
        g[i][j]["weight"] = 1.0 if i // 8 == j // 8 else 0.05
    expected = {i: i // 8 for i in g}
    assert guarded_partition(g) == expected
    for i, j in g.edges:
        g[i][j]["weight"] *= 2**400
    assert guarded_partition(g) == expected


@pytest.mark.parametrize(
    "g",
    [
        nx.empty_graph(0),
        nx.empty_graph(5),
        nx.path_graph(3),
        nx.complete_graph(12),
        nx.cycle_graph(36),
        nx.watts_strogatz_graph(36, 6, 0, seed=7),
    ],
)
def test_abstain(g):
    assert guarded_partition(weighted(g)) is None


@pytest.mark.parametrize(
    "weight", [0, False, -1, float("nan"), float("inf"), "3", None]
)
def test_invalid_strength(weight):
    g = nx.Graph()
    g.add_edge(1, 2, weight=weight)
    with pytest.raises(ValueError):
        guarded_partition(g)
    with pytest.raises(ValueError):
        repeated_partition([g] * 8)


def test_invalid_support():
    with pytest.raises(TypeError):
        guarded_partition(nx.MultiGraph())
    with pytest.raises(TypeError):
        repeated_partition([nx.DiGraph()] * 8)
    with pytest.raises(ValueError):
        guarded_partition(weighted(nx.Graph([(0, 0)])))
    with pytest.raises(ValueError):
        repeated_partition([nx.empty_graph(4) for _ in range(7)] + [nx.empty_graph(5)])
    with pytest.raises(ValueError):
        repeated_partition([nx.empty_graph(5)] * 3)
    with pytest.raises(ValueError):
        repeated_partition(repeat(nx.empty_graph(8)))
    assert repeated_partition([nx.empty_graph(5) for _ in range(8)]) is None


def test_repeated_alignment_and_small_group():
    rng = np.random.default_rng(8352521)
    y = rng.permutation(np.repeat(np.arange(3), [6, 12, 20]))
    expected = {frozenset(np.where(y == i)[0]) for i in range(3)}
    graphs = []
    for _ in range(8):
        g = nx.Graph()
        g.add_nodes_from(rng.permutation(len(y)))
        for a, b in combinations(range(len(y)), 2):
            if rng.random() < (0.37 if y[a] == y[b] else 0.012):
                g.add_edge(a, b, weight=1.0)
        graphs.append(g)
    original = deepcopy(graphs)
    labels = repeated_partition(iter(graphs))
    assert labels is not None and groups(labels) == expected
    for before, after in zip(original, graphs):
        assert nx.utils.graphs_equal(before, after)


def test_check_closure_after_moves():
    from coactivity._blocks import _diagnostic

    graph = nx.stochastic_block_model([25, 25], [[0.42, 0.025], [0.025, 0.42]], seed=0)
    weighted(graph)
    for i, j in combinations(graph, 2):
        if i // 25 == j // 25 and not graph.has_edge(i, j):
            graph.add_edge(i, j, weight=0.1)
    labels = guarded_partition(graph)
    assert labels is not None
    assert _diagnostic(graph, labels).excess <= 2.5


def test_duplicate_references():
    a = weighted(nx.Graph([(0, 1), (2, 3)]))
    b = a.copy()
    b.remove_edge(2, 3)
    with pytest.raises(ValueError, match="distinct"):
        repeated_partition([a, b, a, b])
