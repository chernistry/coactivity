"""Co-activity statistics for sets of account activity series."""
from coactivity._version import __version__
from coactivity.core.analysis import TemporalAnalyzer
from coactivity.core.graph_builder import GraphBuilder
from coactivity.core.results import PairwiseResult
from coactivity.pipeline import analyze_events, replay_manifest
from coactivity.schema import Event, EvidenceResult, ObjectRelation
from coactivity.core.stats_utils import (
    bh_fdr,
    by_fdr,
    stationary_bootstrap_1d,
    stationary_bootstrap_indices,
)

__all__ = [
    "__version__",
    "TemporalAnalyzer",
    "GraphBuilder",
    "PairwiseResult",
    "Event",
    "ObjectRelation",
    "EvidenceResult",
    "analyze_events",
    "replay_manifest",
    "bh_fdr",
    "by_fdr",
    "stationary_bootstrap_1d",
    "stationary_bootstrap_indices",
]
