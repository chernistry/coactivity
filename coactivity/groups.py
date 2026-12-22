"""Bounded overlapping candidate groups. Density is a discovery score only."""
from dataclasses import dataclass
import math

import networkx as nx

from coactivity.candidates import CandidateRun
from coactivity.ingest import InputLimitError
from coactivity.provenance import stable_id
from coactivity.schema import AccessTier, ContractError, Record


@dataclass(frozen=True)
class CandidateGroup(Record):
    group_id: str
    actors: tuple[str, ...]
    density: float
    rarity_weight: float
    event_ids: tuple[str, ...]
    edge_supported_episode_count: int
    namespace: str
    access_tier: AccessTier
    warnings: tuple[str, ...] = ("candidate_only", "group_recovery_not_established", "common_exposure_not_controlled")


def candidate_groups(run: CandidateRun, *, min_size=3, min_rarity=0.0, max_groups=10_000, max_work=1_000_000):
    """Return connected components and overlapping ego groups after rarity filtering.

    This is a sparse baseline, not an optimizer over every dense subgraph. A
    universal object has zero IDF and contributes no edge by default.
    """
    if not isinstance(run, CandidateRun):
        raise ContractError("expected_candidate_run")
    if type(min_size) is not int or min_size < 2 or type(max_groups) is not int or max_groups < 1 or type(max_work) is not int or max_work < 1:
        raise ContractError("invalid_group_limits")
    if type(min_rarity) not in (int, float) or not math.isfinite(min_rarity) or min_rarity < 0:
        raise ContractError("invalid_group_rarity")
    graph = nx.Graph()
    for pair in run.pairs:
        if pair.rarity_score > min_rarity:
            graph.add_edge(pair.actor_a, pair.actor_b, pair=pair)
    proposals = set()
    for component in nx.connected_components(graph):
        if len(component) >= min_size:
            proposals.add(tuple(sorted(component)))
    for actor in sorted(graph):
        group = tuple(sorted({actor, *graph.neighbors(actor)}))
        if len(group) >= min_size:
            proposals.add(group)
    if len(proposals) > max_groups or sum(len(group) for group in proposals)*max(1, len(run.pairs)) > max_work:
        raise InputLimitError("group_work_limit_exceeded")
    result = []
    for group in sorted(proposals):
        members = set(group)
        pairs = [pair for pair in run.pairs if pair.actor_a in members and pair.actor_b in members and pair.rarity_score > min_rarity]
        events = tuple(sorted({key for pair in pairs for key in pair.event_ids}))
        episodes = {item.episode_id for pair in pairs for item in pair.evidence if item.episode_id is not None}
        result.append(CandidateGroup(stable_id("group", {"namespace": run.namespace, "actors": group}), group,
            len(pairs)/(len(group)*(len(group)-1)/2), sum(pair.rarity_score for pair in pairs), events, len(episodes), run.namespace, run.access_tier))
    return tuple(result)
