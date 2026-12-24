from copy import deepcopy
from itertools import combinations, repeat
import networkx as nx
import numpy as np
import pytest
from coactivity import _blocks, _repeated
from coactivity.partitions import guarded_partition, repeated_partition


def weighted(g):
    nx.set_edge_attributes(g, 1.0, "weight")
    return g


def groups(labels):
    return {
        frozenset(x for x in labels if labels[x] == k) for k in set(labels.values())
    }


def blocks(sizes):
    """Consecutive nodes in groups of these sizes."""
    return groups(dict(enumerate(np.repeat(np.arange(len(sizes)), sizes).tolist())))


def planted(rng, sizes, within, between, gap=0.0, noise=0.0):
    """A graph with these groups. Rates are for edges, `gap` and `noise` for the logarithm of their strength."""
    place = np.repeat(np.arange(len(sizes)), sizes)
    same = place[:, None] == place
    seen = np.triu(rng.random(same.shape) < np.where(same, within, between), 1)
    strength = np.exp(rng.normal(gap * same, noise))
    g = nx.empty_graph(len(place))
    g.add_weighted_edges_from((a, b, float(strength[a, b])) for a, b in np.argwhere(seen).tolist())
    return g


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
    "reason,g",
    [
        ("insufficient_gain", nx.gnp_random_graph(40, 0.3, seed=0)),
        ("degree_mismatch", nx.grid_2d_graph(6, 6)),
        ("excess_closure", nx.random_geometric_graph(40, 0.28, seed=0)),
    ],
)
def test_each_check_of_one_graph_withholds_its_partition(reason, g):
    assert guarded_partition(weighted(g)) is None
    assert _blocks._checked_partition(g)[0].reason == reason


@pytest.mark.parametrize("seed", [22, 136, 219])
def test_strengths_of_one_mode_are_not_cut(seed):
    g = nx.complete_graph(12)
    values = np.random.default_rng(seed).lognormal(0, 0.5, g.number_of_edges())
    for (i, j), value in zip(g.edges, values):
        g[i][j]["weight"] = float(value)
    support, mode = _blocks._support(g)
    assert mode == "topology" and support.number_of_edges() == g.number_of_edges()


@pytest.mark.parametrize(
    "reason,seed,rates,uneven",
    [
        ("unstable", 2, [(0.35, 0.02)] * 4 + [(0.75, 0.1)] * 4, 0),
        ("insufficient_gain", 11, [(0.3, 0.24)] * 8, 0),
        ("pair_dispersion", 1, [(0.35, 0.03)] * 8, 0.6),
        ("degree_dispersion", 6, [(0.4, 0.03)] * 8, 0.15),
    ],
)
def test_each_check_of_repeated_graphs_withholds_their_partition(reason, seed, rates, uneven):
    """Three fixed groups of twelve. Rates are for pairs within and between groups."""
    rng = np.random.default_rng(seed)
    factor = np.where(np.arange(36) % 2, 1 - uneven, 1 + uneven)
    graphs = []
    for within, between in rates:
        g = nx.empty_graph(36)
        for a, b in combinations(range(36), 2):
            rate = within if a // 12 == b // 12 else between
            if rng.random() < rate * factor[a] * factor[b]:
                g.add_edge(a, b, weight=1.0)
        graphs.append(g)
    assert repeated_partition(graphs) is None
    assert _repeated.partition(graphs).reason == reason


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
    for count in (3, 11):
        with pytest.raises(ValueError, match="four to ten"):
            repeated_partition([nx.empty_graph(5) for _ in range(count)])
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
    graph = nx.stochastic_block_model([25, 25], [[0.42, 0.025], [0.025, 0.42]], seed=0)
    weighted(graph)
    for i, j in combinations(graph, 2):
        if i // 25 == j // 25 and not graph.has_edge(i, j):
            graph.add_edge(i, j, weight=0.1)
    labels = guarded_partition(graph)
    assert labels is not None
    assert _blocks._diagnostic(graph, labels).excess <= 2.5


@pytest.mark.parametrize(
    "seed,sizes,within,between,gap,noise",
    [
        (11, (7, 8, 10), 0.5, 0.36, 1.9, 0.4),
        (57, (9, 12, 14, 14), 0.4, 0.28, 2.5, 0.5),
        (95, (6, 16), 0.42, 0.24, 2.1, 0.5),
        (472, (5, 18), 0.5, 0.08, 0.0, 0.0),
        # These need the step that moves two linked nodes together. Without it small groups stay merged.
        (20, (4, 5, 6, 6, 6, 20), 0.89, 0.35, 1.7, 0.5),
        (27, (3, 4, 4, 5, 8, 26), 0.72, 0.16, 2.3, 0.5),
        (281, (3, 4, 6, 18, 26), 0.79, 0.22, 1.0, 0.2),
    ],
)
def test_refinement_corrects_the_first_fit(seed, sizes, within, between, gap, noise):
    g = planted(np.random.default_rng(seed), sizes, within, between, gap, noise)
    assert groups(_blocks._checked_partition(g)[0].partition) != blocks(sizes)
    assert groups(guarded_partition(g)) == blocks(sizes)


@pytest.mark.parametrize(
    "seed,sizes,within,between,gap,noise",
    [
        (5, (5, 20, 26), 0.69, 0.27, 0.0, 0.0),  # the links support the groups well
        (1044, (7, 10), 0.4, 0.04, 1.9, 0.5),  # the sizes are similar
    ],
)
def test_refinement_keeps_a_correct_first_fit(seed, sizes, within, between, gap, noise):
    g = planted(np.random.default_rng(seed), sizes, within, between, gap, noise)
    assert groups(_blocks._checked_partition(g)[0].partition) == blocks(sizes)
    assert groups(guarded_partition(g)) == blocks(sizes)


@pytest.mark.parametrize(
    "seed,sizes,within,between,gap,noise",
    [
        (6, (6, 10, 13, 15, 20, 26), 0.24, 0.11, 1.8, 0.5),
        (194, (6, 23), 0.46, 0.18, 0.0, 0.0),
    ],
)
def test_refined_groups_are_connected(seed, sizes, within, between, gap, noise):
    g = planted(np.random.default_rng(seed), sizes, within, between, gap, noise)
    support = _blocks._support(g)[0]
    for group in groups(guarded_partition(g)):
        assert nx.is_connected(support.subgraph(group))


@pytest.mark.parametrize(
    "seed,sizes,layers,within,between",
    [
        (15, (6, 12, 18), 6, 0.2, 0.07),
        (89, (7, 7, 14, 17), 7, 0.3, 0.11),
        (100, (5, 7, 7, 10, 19), 5, 0.28, 0.08),
        (258, (6, 11, 13, 19), 7, 0.17, 0.07),
    ],
)
def test_repeated_graphs_with_groups_of_unequal_size(seed, sizes, layers, within, between):
    rng = np.random.default_rng(seed)
    graphs = [planted(rng, sizes, within, between) for _ in range(layers)]
    assert groups(repeated_partition(graphs)) == blocks(sizes)


def test_duplicate_references():
    a = weighted(nx.Graph([(0, 1), (2, 3)]))
    b = a.copy()
    b.remove_edge(2, 3)
    with pytest.raises(ValueError, match="distinct"):
        repeated_partition([a, b, a, b])
