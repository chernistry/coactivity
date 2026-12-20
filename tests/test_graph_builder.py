"""Tests for coactivity.core.graph_builder."""
from __future__ import annotations

import importlib.util
from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from coactivity.core import graph_builder
from coactivity.core.graph_builder import GraphBuilder

requires_louvain = pytest.mark.skipif(
    importlib.util.find_spec("community") is None,
    reason="optional dependency python-louvain is not installed",
)


@pytest.fixture
def accounts() -> list[str]:
    return ["Alice", "Bob", "Charlie"]


@pytest.fixture
def correlation_matrix(accounts: list[str]) -> pd.DataFrame:
    data = np.array([
        [1.0, 0.8, 0.3],
        [0.8, 1.0, 0.2],
        [0.3, 0.2, 1.0],
    ])
    return pd.DataFrame(data, index=accounts, columns=accounts)


@pytest.fixture
def jaccard_matrix(accounts: list[str]) -> pd.DataFrame:
    data = np.array([
        [1.0, 0.5, 0.1],
        [0.5, 1.0, 0.15],
        [0.1, 0.15, 1.0],
    ])
    return pd.DataFrame(data, index=accounts, columns=accounts)


@pytest.fixture
def builder(accounts: list[str]) -> GraphBuilder:
    return GraphBuilder(
        accounts=accounts,
        correlation_threshold=0.5,
        jaccard_threshold=0.2,
        fdr_alpha=0.05,
    )


class TestGraphBuilderInit:
    """Tests for GraphBuilder initialization."""

    def test_init_stores_accounts(self, accounts: list[str]) -> None:
        builder = GraphBuilder(accounts=accounts)
        assert builder.accounts == accounts

    def test_init_default_thresholds(self, accounts: list[str]) -> None:
        builder = GraphBuilder(accounts=accounts)
        assert builder.correlation_threshold == 0.6
        assert builder.jaccard_threshold == 0.18
        assert builder.fdr_alpha == 0.05

    def test_init_custom_thresholds(self, accounts: list[str]) -> None:
        builder = GraphBuilder(
            accounts=accounts,
            correlation_threshold=0.7,
            jaccard_threshold=0.3,
            fdr_alpha=0.1,
        )
        assert builder.correlation_threshold == 0.7
        assert builder.jaccard_threshold == 0.3
        assert builder.fdr_alpha == 0.1


class TestBuildCorrelationGraph:
    """Tests for build_correlation_graph method."""

    def test_all_nodes_present(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame, accounts: list[str]
    ) -> None:
        graph = builder.build_correlation_graph(correlation_matrix)
        assert set(graph.nodes()) == set(accounts)

    def test_edge_above_threshold(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame
    ) -> None:
        # threshold=0.5, Alice-Bob=0.8 should have edge
        graph = builder.build_correlation_graph(correlation_matrix)
        assert graph.has_edge("Alice", "Bob")

    def test_no_edge_below_threshold(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame
    ) -> None:
        # threshold=0.5, Alice-Charlie=0.3 should NOT have edge
        graph = builder.build_correlation_graph(correlation_matrix)
        assert not graph.has_edge("Alice", "Charlie")

    def test_edge_weight_is_correlation(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame
    ) -> None:
        graph = builder.build_correlation_graph(correlation_matrix)
        assert graph["Alice"]["Bob"]["weight"] == pytest.approx(0.8, rel=0.01)

    def test_community_attribute_exists(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame
    ) -> None:
        graph = builder.build_correlation_graph(correlation_matrix)
        for node in graph.nodes():
            assert "community" in graph.nodes[node]

    def test_empty_matrix(self, builder: GraphBuilder) -> None:
        graph = builder.build_correlation_graph(pd.DataFrame())
        assert graph.number_of_nodes() == len(builder.accounts)
        assert graph.number_of_edges() == 0

    def test_custom_threshold(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame
    ) -> None:
        # With threshold=0.9, no edges should exist (max is 0.8)
        graph = builder.build_correlation_graph(correlation_matrix, threshold=0.9)
        assert graph.number_of_edges() == 0


class TestBuildCombinedGraph:
    """Tests for build_combined_graph method."""

    def test_includes_corr_edges(
        self,
        builder: GraphBuilder,
        correlation_matrix: pd.DataFrame,
        jaccard_matrix: pd.DataFrame,
    ) -> None:
        graph = builder.build_combined_graph(
            corr_mat=correlation_matrix,
            jacc_mat=jaccard_matrix,
        )
        # Alice-Bob has corr=0.8 >= 0.5
        assert graph.has_edge("Alice", "Bob")

    def test_includes_jaccard_edges(
        self,
        builder: GraphBuilder,
        correlation_matrix: pd.DataFrame,
        jaccard_matrix: pd.DataFrame,
    ) -> None:
        graph = builder.build_combined_graph(
            corr_mat=correlation_matrix,
            jacc_mat=jaccard_matrix,
        )
        # Alice-Bob has jaccard=0.5 >= 0.2
        assert graph.has_edge("Alice", "Bob")

    def test_edge_attributes(
        self,
        builder: GraphBuilder,
        correlation_matrix: pd.DataFrame,
        jaccard_matrix: pd.DataFrame,
    ) -> None:
        graph = builder.build_combined_graph(
            corr_mat=correlation_matrix,
            jacc_mat=jaccard_matrix,
        )
        edge_data = graph["Alice"]["Bob"]
        assert "weight" in edge_data
        assert "corr" in edge_data
        assert "jaccard" in edge_data

    def test_weight_calculation(
        self,
        builder: GraphBuilder,
        correlation_matrix: pd.DataFrame,
        jaccard_matrix: pd.DataFrame,
    ) -> None:
        graph = builder.build_combined_graph(
            corr_mat=correlation_matrix,
            jacc_mat=jaccard_matrix,
            weight_alpha=0.6,
            weight_beta=0.4,
        )
        # Alice-Bob: corr=0.8, jaccard=0.5
        # weight = 0.6 * 0.8 + 0.4 * 0.5 = 0.48 + 0.2 = 0.68
        edge_data = graph["Alice"]["Bob"]
        assert edge_data["weight"] == pytest.approx(0.68, rel=0.01)


class TestBuildDirectedGraph:
    """Tests for build_directed_graph method."""

    def test_directed_edges(self, builder: GraphBuilder, accounts: list[str]) -> None:
        score_mat = pd.DataFrame(
            [[0.0, 0.5, 0.1], [0.3, 0.0, 0.2], [0.1, 0.1, 0.0]],
            index=accounts,
            columns=accounts,
        )
        qval_mat = pd.DataFrame(
            [[np.nan, 0.01, 0.5], [0.02, np.nan, 0.3], [0.6, 0.7, np.nan]],
            index=accounts,
            columns=accounts,
        )
        graph = builder.build_directed_graph(score_mat, qval_mat, qval_threshold=0.05)
        # Alice->Bob (q=0.01) and Bob->Alice (q=0.02) should exist
        assert graph.has_edge("Alice", "Bob")
        assert graph.has_edge("Bob", "Alice")
        # Alice->Charlie (q=0.5) should NOT exist
        assert not graph.has_edge("Alice", "Charlie")

    def test_score_attribute(self, builder: GraphBuilder, accounts: list[str]) -> None:
        score_mat = pd.DataFrame(
            [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            index=accounts,
            columns=accounts,
        )
        qval_mat = pd.DataFrame(
            [[np.nan, 0.01, np.nan], [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]],
            index=accounts,
            columns=accounts,
        )
        graph = builder.build_directed_graph(
            score_mat, qval_mat, score_attr="te", qval_threshold=0.05
        )
        assert graph["Alice"]["Bob"]["te"] == pytest.approx(0.5)
        assert "q_te" in graph["Alice"]["Bob"]


class TestGetCommunities:
    """Tests for get_communities method."""

    def test_extracts_communities(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame
    ) -> None:
        graph = builder.build_correlation_graph(correlation_matrix)
        communities = builder.get_communities(graph)
        assert isinstance(communities, dict)
        # All accounts should be in some community
        all_accounts = []
        for accounts_list in communities.values():
            all_accounts.extend(accounts_list)
        assert set(all_accounts) == set(builder.accounts)

    def test_empty_graph(self, builder: GraphBuilder) -> None:
        import networkx as nx

        graph = nx.Graph()
        communities = builder.get_communities(graph)
        assert communities == {}


@requires_louvain
class TestModularitySignificance:
    """Tests for modularity_significance method."""

    def test_returns_tuple(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame
    ) -> None:
        graph = builder.build_correlation_graph(correlation_matrix)
        result = builder.modularity_significance(graph, B=10)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_q_obs_in_range(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame
    ) -> None:
        graph = builder.build_correlation_graph(correlation_matrix)
        Q_obs, p_val = builder.modularity_significance(graph, B=10)
        assert -1.0 <= Q_obs <= 1.0

    def test_p_value_in_range(
        self, builder: GraphBuilder, correlation_matrix: pd.DataFrame
    ) -> None:
        graph = builder.build_correlation_graph(correlation_matrix)
        Q_obs, p_val = builder.modularity_significance(graph, B=10)
        assert 0.0 <= p_val <= 1.0


def test_correlation_aligns_rows_and_keeps_signed_precision(builder, accounts):
    signed = -0.876543210987654
    matrix = pd.DataFrame(
        [[1, signed, 0.1], [signed, 1, 0.2], [0.1, 0.2, 1]],
        index=accounts, columns=accounts,
    ).iloc[[2, 1, 0], [1, 2, 0]]

    graph = builder.build_correlation_graph(matrix)

    assert list(graph.edges) == [("Alice", "Bob")]
    assert graph["Alice"]["Bob"]["weight"] == signed


def test_directed_graph_aligns_independently_reordered_tuple_labels():
    a, b, c = ("site", "a"), ("site", "b"), ("site", "c")
    ids = pd.Index([a, b, c], tupleize_cols=False)
    score = pd.DataFrame(
        [[0, 0.784567891, 0.2], [0.19, 0, 0.3], [0.4, 0.5, 0]],
        index=ids, columns=ids,
    ).iloc[[2, 0, 1], [1, 2, 0]]
    qvalues = pd.DataFrame(
        [[0, 0.013456789, 0.2], [0.09, 0, 0.3], [0.4, 0.5, 0]],
        index=ids, columns=ids,
    ).iloc[[1, 0, 2], [2, 0, 1]]
    pvalues = pd.DataFrame(
        [[0, 0.004567891, 0.02], [0.08, 0, 0.03], [0.04, 0.05, 0]],
        index=ids, columns=ids,
    ).iloc[[0, 2, 1], [1, 0, 2]]

    graph = GraphBuilder(list(ids)).build_directed_graph(
        score, qvalues, p_attr="pvalue", pval_mat=pvalues,
    )

    assert list(graph.edges) == [(a, b)]
    assert graph[a][b] == {"score": 0.784567891, "q_score": 0.013456789, "pvalue": 0.004567891}


def test_combined_graph_resolves_and_preserves_each_exploratory_attribute(builder, accounts):
    corr, crosscorr, jaccard, qvalue = -0.1876432, -0.8543217, 0.2574328, 0.0504321
    matrices = [
        pd.DataFrame(
            [[np.nan, value, np.nan], [value, np.nan, np.nan], [np.nan, np.nan, np.nan]],
            index=accounts, columns=accounts,
        )
        for value in (corr, jaccard, crosscorr, qvalue)
    ]
    graph = builder.build_combined_graph(
        corr_mat=matrices[0].iloc[[2, 0, 1], [1, 2, 0]],
        jacc_mat=matrices[1].iloc[[0, 1, 2], [1, 0, 2]],
        xcorr_mat=matrices[2].iloc[[1, 2, 0], [2, 0, 1]],
        qval_mat=matrices[3].iloc[[1, 0, 2], [0, 1, 2]],
    )

    assert list(graph.edges) == [("Alice", "Bob")]
    assert graph["Alice"]["Bob"] == {
        "corr": corr, "crosscorr": crosscorr, "jaccard": jaccard, "qval": qvalue,
        "weight": 0.6 * abs(crosscorr) + 0.4 * jaccard,
    }


@pytest.mark.parametrize("axis", ["index", "columns"])
@pytest.mark.parametrize("method,argument", [
    ("build_correlation_graph", "correlation_matrix"),
    ("build_combined_graph", "corr_mat"),
    ("build_combined_graph", "jacc_mat"),
    ("build_combined_graph", "xcorr_mat"),
    ("build_combined_graph", "qval_mat"),
    ("build_directed_graph", "score_mat"),
    ("build_directed_graph", "qval_mat"),
    ("build_directed_graph", "pval_mat"),
])
def test_graph_builders_reject_duplicate_axes(builder, correlation_matrix, axis, method, argument):
    duplicate = correlation_matrix.copy()
    setattr(duplicate, axis, ["Alice", "Alice", "Charlie"])
    kwargs = {}
    if method == "build_directed_graph":
        kwargs = {"score_mat": correlation_matrix, "qval_mat": correlation_matrix}
    kwargs[argument] = duplicate
    with pytest.raises(ValueError, match="duplicate labels"):
        getattr(builder, method)(**kwargs)


def test_edge_switch_transition_is_symmetric_with_rejection_holds():
    labels = range(5)
    degree_sequence = (2, 2, 2, 1, 1)
    states = [
        state
        for state in combinations(combinations(labels, 2), 4)
        if tuple(sum(node in edge for edge in state) for node in labels) == degree_sequence
    ]
    assert len(states) == 7
    transitions = {}
    for state in states:
        endpoints = Counter()
        for first, second in permutations(range(len(state)), 2):
            for alternate in (False, True):
                edges, occupied = list(state), set(state)
                graph_builder._switch_edges(edges, occupied, first, second, alternate)
                assert occupied == set(edges)
                endpoint = tuple(sorted(edges))
                assert endpoint in states
                endpoints[endpoint] += 1
        transitions[state] = endpoints

    assert sorted(transitions[state][state] for state in states) == [12] + [16] * 6
    for left, right in combinations(states, 2):
        assert transitions[left][right] == transitions[right][left]


@requires_louvain
def test_weighted_hub_replays_independently_with_canonical_scoring(builder, monkeypatch):
    nodes = [("site", "first"), "b", 3, "d", "e", "f"]
    graph = nx.Graph(purpose="input")
    graph.add_node("isolate", annotations=["keep"])
    for i, node in enumerate(nodes):
        attributes = {"weight": i + 1.123456789} if i else {}
        if i == 1:
            attributes["weight"] = 2**53 + 1
        graph.add_edge(node, nodes[(i + 1) % len(nodes)], **attributes)
    original_graph = deepcopy(graph)

    walks = []
    scores = []
    original_walk = graph_builder._walk_topology
    original_partition = graph_builder.community_louvain.best_partition

    def record_walk(start, rng):
        endpoint = original_walk(start, rng)
        walks.append((tuple(start), tuple(endpoint)))
        return endpoint

    def record_partition(graph, *, weight, random_state):
        assert (weight, random_state) == ("weight", 42)
        scores.append((tuple(graph), tuple(graph.degree), tuple(graph.edges(data=weight))))
        return original_partition(graph, weight=weight, random_state=random_state)

    monkeypatch.setattr(graph_builder, "_walk_topology", record_walk)
    monkeypatch.setattr(graph_builder.community_louvain, "best_partition", record_partition)
    draws = np.int64(12)
    observed = builder.modularity_significance(graph, B=draws, random_state=17)
    first_walks = walks.copy()
    first_scores = scores.copy()
    assert nx.utils.graphs_equal(graph, original_graph)
    assert len(walks) == len(scores) == draws + 1
    assert all(start == walks[0][1] for start, _ in walks[1:])
    assert any(tuple(sorted(endpoint)) != tuple(sorted(walks[0][0])) for _, endpoint in walks[1:])
    assert any(edges != scores[0][2] for _, _, edges in scores[1:])

    expected_weights = sorted(data.get("weight", 1.0) for _, _, data in graph.edges(data=True))
    for node_order, degree_map, edges in scores:
        assert node_order == tuple(range(len(graph)))
        assert degree_map == scores[0][1]
        actual_weights = sorted(weight for _, _, weight in edges)
        assert actual_weights == expected_weights
        assert list(map(type, actual_weights)) == list(map(type, expected_weights))
        assert [(u, v) for u, v, _ in edges] == sorted((u, v) for u, v, _ in edges)

    reordered = nx.Graph()
    reordered.add_nodes_from(reversed(list(graph.nodes)))
    reordered.add_edges_from((v, u, data) for u, v, data in reversed(list(graph.edges(data=True))))
    walks.clear()
    scores.clear()
    assert builder.modularity_significance(reordered, B=draws, random_state=17) == observed
    assert walks == first_walks
    assert scores == first_scores


@requires_louvain
def test_modularity_star_holds_have_fixed_proposal_budget(builder, monkeypatch):
    graph = nx.star_graph(5)
    original_switch = graph_builder._switch_edges
    attempts = []

    def record_switch(edges, occupied, first, second, alternate):
        attempts.append((first, second))
        return original_switch(edges, occupied, first, second, alternate)

    monkeypatch.setattr(graph_builder, "_switch_edges", record_switch)
    _, pvalue = builder.modularity_significance(graph, B=3, random_state=8)
    assert len(attempts) == (3 + 1) * 10 * graph.number_of_edges()
    assert all(first != second for first, second in attempts)
    assert pvalue == 1


@requires_louvain
@pytest.mark.parametrize("graph", [nx.complete_graph(2), nx.complete_graph(5)])
def test_modularity_uniform_fixed_topology_ties_give_p_one(builder, graph):
    nx.set_edge_attributes(graph, 2.75, "weight")
    assert builder.modularity_significance(graph, B=8, random_state=2)[1] == 1


@pytest.mark.parametrize("draws", [0, -1, 1.5, 2.0, True, np.bool_(False)])
def test_modularity_rejects_invalid_draw_counts(builder, draws):
    with pytest.raises(ValueError, match="positive integer"):
        builder.modularity_significance(nx.path_graph(4), B=draws)


@pytest.mark.parametrize("graph", [
    nx.DiGraph([("a", "b")]),
    nx.MultiGraph([("a", "b"), ("b", "a")]),
    nx.Graph([("a", "a")]),
])
def test_modularity_rejects_directed_multi_and_loop_graphs(builder, graph):
    with pytest.raises(ValueError, match="simple undirected graph"):
        builder.modularity_significance(graph, B=1)


@pytest.mark.parametrize("weight", [-1, np.nan, np.inf, None, "1.0", 1 + 2j, np.complex64(1)])
def test_modularity_rejects_invalid_weights(builder, weight):
    graph = nx.Graph()
    graph.add_edge("a", "b", weight=weight)
    with pytest.raises(ValueError, match="finite nonnegative edge weights"):
        builder.modularity_significance(graph, B=1)


@pytest.mark.parametrize("edges", [
    [],
    [("a", "b", 0)],
    [("a", "b", 1e308), ("b", "c", 1e308)],
])
def test_modularity_rejects_nonpositive_or_infinite_total_weight(builder, edges):
    graph = nx.Graph()
    graph.add_weighted_edges_from(edges)
    with pytest.raises(ValueError, match="positive finite total"):
        builder.modularity_significance(graph, B=1)


@requires_louvain
@pytest.mark.parametrize("failure_call", [1, 3])
def test_modularity_propagates_louvain_failures(builder, monkeypatch, failure_call):
    original = graph_builder.community_louvain.best_partition
    calls = 0

    def fail(graph, **kwargs):
        nonlocal calls
        calls += 1
        if calls == failure_call:
            raise RuntimeError("failed scoring")
        return original(graph, **kwargs)

    monkeypatch.setattr(graph_builder.community_louvain, "best_partition", fail)
    with pytest.raises(RuntimeError, match="failed scoring"):
        builder.modularity_significance(nx.cycle_graph(5), B=3, random_state=7)


@requires_louvain
def test_modularity_rejects_nonfinite_quality_score(builder, monkeypatch):
    monkeypatch.setattr(nx.algorithms.community.quality, "modularity", lambda *a, **kw: np.nan)
    with pytest.raises(ValueError, match="nonfinite score"):
        builder.modularity_significance(nx.cycle_graph(5), B=3, random_state=7)


@requires_louvain
@pytest.mark.parametrize("weight", [5e-324, 1e-200, 1e200, 1e308])
def test_modularity_normalizes_extreme_finite_scales(builder, weight):
    graph = nx.Graph()
    graph.add_edge("a", "b", weight=weight)
    assert builder.modularity_significance(graph, B=2, random_state=2) == (0.0, 1.0)
    assert graph["a"]["b"]["weight"] == weight


@requires_louvain
def test_modularity_rejects_unrepresentable_scaled_weight_range(builder):
    graph = nx.Graph()
    graph.add_weighted_edges_from([("a", "b", 1e308), ("b", "c", 5e-324)])
    with pytest.raises(ValueError, match="underflow"):
        builder.modularity_significance(graph, B=2, random_state=2)
