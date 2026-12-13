"""Graph building utilities for co-activity analysis.

Provides GraphBuilder for constructing correlation, combined and directed graphs.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

try:
    import community.community_louvain as community_louvain
except ImportError:
    community_louvain = None  # type: ignore

logger = logging.getLogger(__name__)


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
        graph = nx.Graph()
        for u in self.accounts:
            graph.add_node(u)

        if correlation_matrix.empty:
            return graph

        cols = correlation_matrix.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                u1, u2 = cols[i], cols[j]
                val = correlation_matrix.iloc[i, j]
                if abs(val) >= ct:
                    graph.add_edge(u1, u2, weight=round(val, 3))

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
                        weight=round(weight, 3),
                        corr=round(corr, 3) if not np.isnan(corr) else None,
                        crosscorr=round(xr, 3) if not np.isnan(xr) else None,
                        qval=round(qv, 3) if not np.isnan(qv) else None,
                        jaccard=round(j_like, 3),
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
        accounts = list(score_mat.columns) if not score_mat.empty else self.accounts

        G = nx.DiGraph()
        for u in accounts:
            G.add_node(u)

        for i, u in enumerate(accounts):
            for j, v in enumerate(accounts):
                if i == j:
                    continue
                try:
                    qv = float(qval_mat.iat[i, j])
                    sval = float(score_mat.iat[i, j])
                except Exception:
                    continue
                if not np.isnan(qv) and qv <= qt and not np.isnan(sval):
                    edge_data = {score_attr: sval, f"q_{score_attr}": qv}
                    if p_attr and pval_mat is not None:
                        try:
                            edge_data[p_attr] = float(pval_mat.iat[i, j])
                        except Exception:
                            pass
                    G.add_edge(u, v, **edge_data)
        return G

    def modularity_significance(
        self, G: nx.Graph, B: int = 500, random_state: Optional[int] = None
    ) -> Tuple[float, float]:
        """Test observed modularity vs degree-preserving null.

        Args:
            G: Input graph.
            B: Number of permutations.
            random_state: Random seed.

        Returns:
            (Q_obs, p_value) where p-value = P(Q_null >= Q_obs).
        """
        if community_louvain is None:
            raise ImportError(
                "Modularity significance needs the optional package "
                "python-louvain. Install the package with the [community] extra."
            )
        try:
            part = community_louvain.best_partition(G, weight="weight", random_state=42)
        except Exception:
            part = {n: 0 for n in G.nodes}
        try:
            Q_obs = nx.algorithms.community.quality.modularity(
                G, self._part_to_communities(part), weight="weight"
            )
        except Exception:
            Q_obs = 0.0

        rng = np.random.default_rng(random_state)
        ge = 0
        m = G.number_of_edges()
        for _ in range(max(1, int(B))):
            H = G.copy()
            try:
                nx.double_edge_swap(H, nswap=max(1, 10 * m), max_tries=100 * m)
            except Exception:
                pass
            try:
                p_b = community_louvain.best_partition(
                    H, weight="weight", random_state=int(rng.integers(0, 1_000_000))
                )
                Q_b = nx.algorithms.community.quality.modularity(
                    H, self._part_to_communities(p_b), weight="weight"
                )
            except Exception:
                Q_b = 0.0
            if Q_b >= Q_obs:
                ge += 1
        p_val = (ge + 1.0) / float(B + 1.0)
        return float(Q_obs), float(p_val)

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
    def _get_val(mat: Optional[pd.DataFrame], u: str, v: str) -> float:
        """Safely get value from matrix."""
        if mat is None or mat.empty:
            return np.nan
        try:
            return float(mat.loc[u, v])
        except Exception:
            return np.nan
