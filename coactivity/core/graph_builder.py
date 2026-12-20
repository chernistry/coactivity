"""Graph building utilities for co-activity analysis.

Provides GraphBuilder for constructing correlation, combined and directed graphs.
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Hashable
from numbers import Integral, Number
from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd

try:
    import community.community_louvain as community_louvain
except ImportError:
    community_louvain = None  # type: ignore

logger = logging.getLogger(__name__)

_Edge = Tuple[int, int]
_Weight = Union[int, float]


def _ordered_edge(u: int, v: int) -> _Edge:
    return (u, v) if u < v else (v, u)


def _switch_edges(
    edges: List[_Edge], occupied: set[_Edge], first: int, second: int, alternate: bool
) -> None:
    old_first = edges[first]
    old_second = edges[second]
    a, b = old_first
    c, d = old_second
    if a in old_second or b in old_second:
        return
    if alternate:
        c, d = d, c
    new_first = _ordered_edge(a, c)
    new_second = _ordered_edge(b, d)
    if new_first in occupied or new_second in occupied:
        return
    occupied.remove(old_first)
    occupied.remove(old_second)
    occupied.add(new_first)
    occupied.add(new_second)
    edges[first] = new_first
    edges[second] = new_second


def _walk_topology(start: List[_Edge], rng: np.random.Generator) -> List[_Edge]:
    """Walk for a fixed number of proposals, holding on invalid switches."""
    edges = start.copy()
    edge_count = len(edges)
    if edge_count < 2:
        return edges
    occupied = set(edges)
    for _ in range(10 * edge_count):
        first = int(rng.integers(edge_count))
        second = int(rng.integers(edge_count - 1))
        if second >= first:
            second += 1
        _switch_edges(edges, occupied, first, second, bool(rng.integers(2)))
    return edges


def _validated_weight(value: object) -> _Weight:
    message = "modularity requires finite nonnegative edge weights"
    if not isinstance(value, (Number, np.bool_)) or np.iscomplexobj(value):
        raise ValueError(message)
    try:
        weight = float(value)
        negative = value < 0
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(weight) or negative:
        raise ValueError(message)
    return int(value) if isinstance(value, Integral) else weight


class GraphBuilder:
    """Builds NetworkX graphs from analysis matrices."""

    def __init__(
        self,
        accounts: List[str],
        correlation_threshold: float = 0.6,
        jaccard_threshold: float = 0.18,
        fdr_alpha: float = 0.05,
    ):
        """Initialize GraphBuilder.

        Args:
            accounts: List of account identifiers.
            correlation_threshold: Default threshold for correlation edges.
            jaccard_threshold: Default threshold for Jaccard edges.
            fdr_alpha: Default FDR alpha for q-value thresholds.
        """
        self.accounts = accounts
        self.correlation_threshold = correlation_threshold
        self.jaccard_threshold = jaccard_threshold
        self.fdr_alpha = fdr_alpha

    @staticmethod
    def _part_to_communities(part: Dict[str, int]) -> List[List[str]]:
        """Convert partition dict to list of communities."""
        comm: Dict[int, List[str]] = defaultdict(list)
        for node, c in part.items():
            comm[int(c)].append(node)
        return list(comm.values())

    def _apply_community_detection(self, graph: nx.Graph) -> None:
        """Apply Louvain community detection to graph in-place."""
        if community_louvain is None and graph.number_of_edges() > 0:
            logger.warning(
                "python-louvain is not installed; communities are not detected. "
                "Install the package with the [community] extra."
            )
        if graph.number_of_edges() == 0 or community_louvain is None:
            default_partition = {node: 0 for node in graph.nodes()}
            nx.set_node_attributes(graph, default_partition, "community")
            return
        try:
            partition: Dict[str, int] = community_louvain.best_partition(
                graph, weight="weight", random_state=42
            )
            nx.set_node_attributes(graph, partition, "community")
            logger.info(
                "Community detection: %d communities found.",
                len(set(partition.values())),
            )
        except Exception as e:
            logger.error("Community detection failed: %s", e)
            default_partition = {node: 0 for node in graph.nodes()}
            nx.set_node_attributes(graph, default_partition, "community")

    def build_correlation_graph(
        self,
        correlation_matrix: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> nx.Graph:
        """Build graph from correlation matrix.

        Args:
            correlation_matrix: Account-by-account correlation DataFrame.
            threshold: Correlation threshold for edges. Uses default if None.

        Returns:
            NetworkX Graph with community attributes.
        """
        ct = threshold if threshold is not None else self.correlation_threshold
        self._validate_axes(correlation_matrix)
        graph = nx.Graph()
        for u in self.accounts:
            graph.add_node(u)

        if correlation_matrix.empty:
            return graph

        cols = correlation_matrix.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                u1, u2 = cols[i], cols[j]
                val = self._get_val(correlation_matrix, u1, u2)
                if abs(val) >= ct:
                    graph.add_edge(u1, u2, weight=val)

        self._apply_community_detection(graph)
        logger.info(
            "Correlation graph: %d nodes, %d edges (threshold %.2f).",
            graph.number_of_nodes(),
            graph.number_of_edges(),
            ct,
        )
        return graph

    def build_combined_graph(
        self,
        corr_mat: Optional[pd.DataFrame] = None,
        jacc_mat: Optional[pd.DataFrame] = None,
        xcorr_mat: Optional[pd.DataFrame] = None,
        qval_mat: Optional[pd.DataFrame] = None,
        corr_threshold: Optional[float] = None,
        jaccard_threshold: Optional[float] = None,
        qval_threshold: Optional[float] = None,
        weight_alpha: float = 0.6,
        weight_beta: float = 0.4,
    ) -> nx.Graph:
        """Build graph using combined evidence from multiple matrices.

        Edge inclusion if any of:
        - |corr| >= corr_threshold
        - qval <= qval_threshold (cross-correlation)
        - jaccard >= jaccard_threshold

        Args:
            corr_mat: Correlation matrix.
            jacc_mat: Jaccard matrix.
            xcorr_mat: Cross-correlation max matrix.
            qval_mat: Q-value matrix for cross-correlation.
            corr_threshold: Threshold for correlation.
            jaccard_threshold: Threshold for Jaccard.
            qval_threshold: Threshold for q-values.
            weight_alpha: Weight for correlation component.
            weight_beta: Weight for Jaccard component.

        Returns:
            NetworkX Graph with combined evidence edges.
        """
        ct = corr_threshold if corr_threshold is not None else self.correlation_threshold
        jt = jaccard_threshold if jaccard_threshold is not None else self.jaccard_threshold
        qt = qval_threshold if qval_threshold is not None else self.fdr_alpha

        self._validate_axes(corr_mat, jacc_mat, xcorr_mat, qval_mat)
        graph = nx.Graph()
        for u in self.accounts:
            graph.add_node(u)

        for i in range(len(self.accounts)):
            for j in range(i + 1, len(self.accounts)):
                u, v = self.accounts[i], self.accounts[j]

                corr = self._get_val(corr_mat, u, v)
                jacc = self._get_val(jacc_mat, u, v)
                xr = self._get_val(xcorr_mat, u, v)
                qv = self._get_val(qval_mat, u, v)

                include = False
                if not np.isnan(corr) and abs(corr) >= ct:
                    include = True
                if not np.isnan(qv) and qv <= qt and not np.isnan(xr):
                    include = True
                if not np.isnan(jacc) and jacc >= jt:
                    include = True

                if include:
                    corr_like = max(
                        abs(corr) if not np.isnan(corr) else 0.0,
                        abs(xr) if not np.isnan(xr) else 0.0,
                    )
                    j_like = jacc if not np.isnan(jacc) else 0.0
                    weight = weight_alpha * corr_like + weight_beta * j_like
                    graph.add_edge(
                        u,
                        v,
                        weight=weight,
                        corr=corr if not np.isnan(corr) else None,
                        crosscorr=xr if not np.isnan(xr) else None,
                        qval=qv if not np.isnan(qv) else None,
                        jaccard=j_like,
                    )

        self._apply_community_detection(graph)
        return graph

    def build_directed_graph(
        self,
        score_mat: pd.DataFrame,
        qval_mat: pd.DataFrame,
        qval_threshold: Optional[float] = None,
        score_attr: str = "score",
        p_attr: Optional[str] = None,
        pval_mat: Optional[pd.DataFrame] = None,
    ) -> nx.DiGraph:
        """Build directed graph from score and q-value matrices.

        Args:
            score_mat: Directed score matrix (for example a directed association score).
            qval_mat: Q-value matrix.
            qval_threshold: Threshold for q-values.
            score_attr: Attribute name for score on edges.
            p_attr: Attribute name for p-value on edges.
            pval_mat: Optional p-value matrix.

        Returns:
            NetworkX DiGraph.
        """
        qt = qval_threshold if qval_threshold is not None else self.fdr_alpha
        self._validate_axes(score_mat, qval_mat, pval_mat)
        accounts = list(score_mat.columns) if not score_mat.empty else self.accounts

        G = nx.DiGraph()
        for u in accounts:
            G.add_node(u)

        for u in accounts:
            for v in accounts:
                if u == v:
                    continue
                qv = self._get_val(qval_mat, u, v)
                sval = self._get_val(score_mat, u, v)
                if not np.isnan(qv) and qv <= qt and not np.isnan(sval):
                    edge_data = {score_attr: sval, f"q_{score_attr}": qv}
                    if p_attr and pval_mat is not None:
                        try:
                            edge_data[p_attr] = float(pval_mat.at[u, v])
                        except (KeyError, TypeError, ValueError, OverflowError):
                            pass
                    G.add_edge(u, v, **edge_data)
        return G

    def modularity_significance(
        self, G: nx.Graph, B: int = 500, random_state: Optional[int] = None
    ) -> Tuple[float, float]:
        """Return observed weighted Louvain modularity and its upper-tail rank p-value.

        The null is uniform simple topology conditional on labeled degrees,
        with the observed weight multiset placed uniformly and independently.
        Equal-length reversible walks from a shared hub make the observed and
        surrogate topologies exchangeable conditional on the hub under that
        null. Short walks can reduce power. Each rank comparison uses the same
        canonical graph ordering and fixed Louvain seed. The p-value is one plus
        the number of surrogate scores at least as high as observed, divided by
        one plus the number of surrogates.

        G must be simple, undirected and loop-free with finite nonnegative edge
        weights and positive finite total weight. Unweighted edges count as one.
        Extreme scales are normalized by a common power of two; a weight range
        that would erase a positive edge through underflow is rejected.
        B gives the number of surrogate endpoints.
        """
        if isinstance(B, (bool, np.bool_)) or not isinstance(B, Integral) or B < 1:
            raise ValueError("B must be a positive integer")
        if (
            not isinstance(G, nx.Graph)
            or G.is_directed()
            or G.is_multigraph()
            or nx.number_of_selfloops(G)
        ):
            raise ValueError("modularity requires a simple undirected graph without self-loops")

        # Use the same labeled node order for every topology, including isolates.
        # The identity fallback breaks equal-representation ties for custom labels.
        nodes = sorted(
            G,
            key=lambda node: (
                type(node).__module__, type(node).__qualname__, repr(node), id(node),
            ),
        )
        node_ids = {node: i for i, node in enumerate(nodes)}
        weighted_edges = sorted(
            (_ordered_edge(node_ids[u], node_ids[v]), _validated_weight(data.get("weight", 1.0)))
            for u, v, data in G.edges(data=True)
        )
        edges = [edge for edge, _ in weighted_edges]
        weights = [weight for _, weight in weighted_edges]
        total_weight = sum(float(weight) for weight in weights)
        if not 0 < total_weight < math.inf:
            raise ValueError("modularity requires positive finite total edge weight")
        # A common positive scale preserves modularity while avoiding overflow
        # or underflow inside the scorer's products and squared totals.
        if not 2.0**-128 <= total_weight <= 2.0**128:
            exponent = math.frexp(float(max(weights)))[1]
            scaled = [math.ldexp(float(weight), -exponent) for weight in weights]
            if any(weight > 0 and value == 0 for weight, value in zip(weights, scaled)):
                raise ValueError("edge weight range is too wide to normalize without underflow")
            weights = scaled
        if community_louvain is None:
            raise ImportError(
                "Modularity significance needs the optional package "
                "python-louvain. Install the package with the [community] extra."
            )

        observed = self._score_modularity(len(nodes), edges, weights)
        rng = np.random.default_rng(random_state)
        hub = _walk_topology(edges, rng)
        exceedances = 0
        draws = int(B)
        for _ in range(draws):
            endpoint = sorted(_walk_topology(hub, rng))
            endpoint_weights = [weights[i] for i in rng.permutation(len(weights))]
            score = self._score_modularity(len(nodes), endpoint, endpoint_weights)
            if score >= observed:
                exceedances += 1
        return observed, (1 + exceedances) / (draws + 1)

    def _score_modularity(
        self, node_count: int, edges: List[_Edge], weights: List[_Weight]
    ) -> float:
        graph = nx.Graph()
        graph.add_nodes_from(range(node_count))
        graph.add_weighted_edges_from((u, v, weight) for (u, v), weight in zip(edges, weights))
        partition = community_louvain.best_partition(graph, weight="weight", random_state=42)
        score = nx.algorithms.community.quality.modularity(
            graph, self._part_to_communities(partition), weight="weight"
        )
        if not math.isfinite(score):
            raise ValueError("modularity scorer returned a nonfinite score")
        return float(score)

    def get_communities(self, graph: nx.Graph) -> Dict[int, List[str]]:
        """Extract communities from graph.

        Args:
            graph: Graph with 'community' node attribute.

        Returns:
            Dict mapping community ID to list of accounts.
        """
        if not graph or not graph.nodes():
            return {}
        communities: Dict[int, List[str]] = defaultdict(list)
        for node, data in graph.nodes(data=True):
            cid = data.get("community", -1)
            communities[cid].append(node)
        return dict(
            sorted(communities.items(), key=lambda x: (len(x[1]), x[0]), reverse=True)
        )

    @staticmethod
    def _validate_axes(*matrices: Optional[pd.DataFrame]) -> None:
        for matrix in matrices:
            if matrix is not None and (not matrix.index.is_unique or not matrix.columns.is_unique):
                raise ValueError("evidence matrices must have unique axes (duplicate labels found)")

    @staticmethod
    def _get_val(mat: Optional[pd.DataFrame], u: Hashable, v: Hashable) -> float:
        """Read evidence at a labeled source and target."""
        if mat is None or mat.empty:
            return np.nan
        try:
            return float(mat.at[u, v])
        except (KeyError, TypeError, ValueError, OverflowError):
            return np.nan
