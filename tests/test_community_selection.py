"""Fast checks for the opt-in partition and the blind development protocol."""

import json
import math
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pytest

from coactivity.communities import _connected, _penalty, consensus_partition

ROOT = Path(__file__).resolve().parents[1]


def test_empty_and_isolated_nodes_need_no_optional_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "community", None)
    assert consensus_partition(nx.Graph()) == {}
    graph = nx.empty_graph(["a", 2, ("b",)])
    assert consensus_partition(graph) == {"a": 0, 2: 1, ("b",): 2}
    graph.add_edge(2, "a", weight=1)
    with pytest.raises(ImportError, match=r"coactivity\[community\]"):
        consensus_partition(graph)


@pytest.mark.parametrize("kind", [nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph, dict])
def test_only_simple_undirected_graphs(kind):
    with pytest.raises(TypeError, match="simple undirected"):
        consensus_partition(kind())


@pytest.mark.parametrize(
    "value", [None, 0, -1, math.inf, math.nan, True, "1", 1j, 10**500]
)
def test_invalid_weights(value):
    graph = nx.Graph()
    graph.add_edge(1, 2, weight=value)
    with pytest.raises(ValueError, match="weight"):
        consensus_partition(graph)


def test_missing_weight_self_loop_and_underflow():
    graph = nx.Graph()
    graph.add_edge(1, 2)
    with pytest.raises(ValueError, match="weight"):
        consensus_partition(graph)
    graph[1][2]["weight"] = 1e-300
    graph.add_edge(2, 3, weight=1e300)
    with pytest.raises(ValueError, match="range"):
        consensus_partition(graph)
    graph.add_edge(1, 1, weight=1)
    with pytest.raises(ValueError, match="Self-loops"):
        consensus_partition(graph)


def test_connected_refinement_and_known_density():
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 4), (1, 2, 1), (2, 3, 4)])
    groups = {0: 0, 1: 0, 2: 1, 3: 1}
    mass = dict.fromkeys(graph, 1)
    assert _penalty(graph, groups, mass) == pytest.approx((4 - 0.25) / math.log(16))
    assert _penalty(graph, mass, mass) is None
    assert _connected(graph, {0: 0, 1: 1, 2: 1, 3: 0}) == {0: 0, 1: 1, 2: 1, 3: 2}


def test_consensus_freezes_seeds_keeps_weights_and_ignores_attributes(monkeypatch):
    backend = pytest.importorskip("community.community_louvain")
    graph = nx.Graph()
    graph.add_weighted_edges_from([("a", 1, 4), (1, "b", 4), ("b", "a", 4), (3, 4, 2)])
    graph.add_node(5)
    nx.set_node_attributes(graph, 0, "community")
    original = graph.copy()
    calls = []
    best_partition = backend.best_partition

    def record(g, *, weight, random_state):
        calls.append((weight, random_state))
        assert all(not data for _, data in g.nodes(data=True))
        return best_partition(g, weight=weight, random_state=random_state)

    monkeypatch.setattr(backend, "best_partition", record)
    result = consensus_partition(graph)
    assert calls == [("weight", seed) for seed in (42, 7, 19, 73, 101, 42)]
    assert result == {"a": 0, 1: 0, "b": 0, 3: 1, 4: 1, 5: 2}
    assert nx.utils.graphs_equal(graph, original)
    assert consensus_partition(graph) == result
    nx.set_node_attributes(graph, {n: i for i, n in enumerate(graph)}, "community")
    assert consensus_partition(graph) == result


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("community.community_louvain")
    monkeypatch.syspath_prepend(str(ROOT))
    from benchmarks.community_selection import study

    return study


def test_exact_adjusted_rand_and_paired_family_resampling(study):
    a = dict(enumerate([0, 0, 1, 1]))
    b = dict(enumerate([2, 3, 2, 3]))
    assert study.adjusted_rand(a, b) == -0.5
    assert study.adjusted_rand(a, {i: 1 - v for i, v in a.items()}) == 1
    assert study.adjusted_rand({}, {}) == 1
    with pytest.raises(ValueError, match="identical nodes"):
        study.adjusted_rand(a, {})
    assert study.paired_interval([[0.25], [-0.125] * 7]) == [0.0625, 0.0625]


def test_frozen_development_receipt_and_blind_graph(study):
    receipt = ROOT / "research/community-selection-results/development.json"
    development = json.loads(receipt.read_text(encoding="utf-8"))
    # test_replays.py ties this stored receipt to the current sources
    development = dict(development, source_sha256=study.code_hashes())
    study.check_selection(development)
    assert len(set(study.METHODS)) == 20
    with pytest.raises(ValueError, match="selection"):
        study.check_selection(dict(development, winner="baseline"))
    with pytest.raises(ValueError, match="source"):
        study.check_selection(dict(development, source_sha256={}))
    unknown = dict.fromkeys(development["source_sha256"], "0" * 64)
    with pytest.raises(ValueError, match="source"):
        study.check_selection(dict(development, source_sha256=unknown))
    graph, truth = study.sample("disconnected", study.DEVELOPMENT, 0)
    assert len(list(nx.isolates(graph))) >= 8
    assert not graph.graph and all(not data for _, data in graph.nodes(data=True))
    assert all(data.keys() == {"weight"} for _, _, data in graph.edges(data=True))
    assert set(truth) == set(graph)
    assert study.Comparison(graph).evaluate(study.SELECTED) == consensus_partition(
        graph
    )


@pytest.mark.parametrize("factor", [10, 0.1, 1 / 60, 1 / 3600, 3.3])
@pytest.mark.parametrize("counts", [1, 5])
def test_tied_weights_do_not_depend_on_their_unit(counts, factor):
    """Exact and rounded changes of unit. 0.7.0 fails for both, division by the largest weight for the second."""
    pytest.importorskip("community.community_louvain")
    for seed in range(40):
        graph = nx.gnp_random_graph(30, 0.15, seed=seed)
        draw = np.random.default_rng(seed)
        for u, v in graph.edges:
            graph[u][v]["weight"] = int(draw.integers(1, counts + 1))
        scaled = graph.copy()
        for u, v in scaled.edges:
            scaled[u][v]["weight"] *= factor
        assert consensus_partition(scaled) == consensus_partition(graph), seed
