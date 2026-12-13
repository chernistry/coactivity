"""Tests for coactivity.core.graph_builder."""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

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
