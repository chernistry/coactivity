"""Bounded public synthetic referral and reward traces for human review."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import networkx as nx

from coactivity.ingest import InputLimitError
from coactivity.process import ProcessLog
from coactivity.schema import AccessTier, ContractError, Record

_SCOPE = "synthetic-flows"
_LIMIT = 10_000
_PARENTS = {
    "referral": (),
    "reward": ("referral",),
    "reversal": ("reward",),
    "retry": ("referral", "reward", "reversal"),
}
Route = tuple[str, str]


@dataclass(frozen=True)
class FlowEpisode(Record):
    episode_id: str
    event_ids: tuple[str, ...]
    relation_ids: tuple[str, ...]
    receipt_ids: tuple[str, ...]
    referrals: tuple[Route, ...]
    fan_in: tuple[tuple[str, int], ...]
    fan_out: tuple[tuple[str, int], ...]
    retries: int
    rewarded: tuple[Route, ...]
    reversed: tuple[Route, ...]
    abstentions: tuple[str, ...]


@dataclass(frozen=True)
class RouteSummary(Record):
    origin: str
    destination: str
    rewarded_episodes: tuple[str, ...]
    reversed_episodes: tuple[str, ...]
    unresolved_episodes: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class FlowRun(Record):
    namespace: str
    access_tier: AccessTier
    layer: str
    min_episodes: int
    episodes: tuple[FlowEpisode, ...]
    routes: tuple[RouteSummary, ...]
    review_boundary: str = "synthetic_human_review_only"
    action_authorized: bool = False


def _episode(key, rows, relation_ids, parents, by_id, receipts):
    graph = nx.DiGraph()
    issues = set()
    referrals = {}
    children = defaultdict(list)
    retries = 0
    for event in rows:
        kind = event.event_type
        receipt = event.provenance_id
        if receipt == "local":
            issues.add("missing_receipt")
        elif receipts[receipt] != 1:
            issues.add("ambiguous_receipt")
        links = tuple(parents.predecessors(event.event_id))
        if kind == "referral":
            if links or event.target_id is None:
                raise ContractError("invalid_referral_endpoints")
            edge = event.actor_id, event.target_id
            if edge[0] == edge[1]:
                raise ContractError("self_referral")
            if graph.has_edge(*edge):
                issues.add("ambiguous_referral")
            graph.add_edge(*edge)
            referrals[event.event_id] = edge
            continue
        if event.target_id is not None:
            raise ContractError("unexpected_flow_target")
        retries += int(kind == "retry")
        for link in links:
            parent = by_id[link]
            if parent.episode_id != key:
                raise ContractError("cross_episode_flow")
            if parent.event_type not in _PARENTS[kind]:
                raise ContractError("invalid_flow_parent_type")
            actor = parent.target_id if kind == "reward" else parent.actor_id
            if event.actor_id != actor:
                issues.add("receipt_endpoint_mismatch")
        if len(links) != 1:
            issues.add("ambiguous_parent" if links else "missing_parent")
        elif kind != "retry":
            children[links[0]].append(event.event_id)
    if not nx.is_directed_acyclic_graph(graph):
        raise ContractError("referral_cycle")

    rewarded, reversed_routes = [], []
    for referral, edge in referrals.items():
        rewards = children[referral]
        if len(rewards) != 1:
            issues.add("ambiguous_reward" if rewards else "missing_reward")
            continue
        reversals = children[rewards[0]]
        if len(reversals) > 1:
            issues.add("ambiguous_reversal")
        elif reversals:
            reversed_routes.append(edge)
        else:
            rewarded.append(edge)
    # Preserve referral structure even when receipt ambiguity blocks all counts.
    return FlowEpisode(
        key,
        tuple(e.event_id for e in rows),
        tuple(relation_ids),
        tuple(e.provenance_id for e in rows),
        tuple(sorted(graph.edges)),
        tuple(sorted(graph.in_degree())),
        tuple(sorted(graph.out_degree())),
        retries,
        () if issues else tuple(sorted(rewarded)),
        () if issues else tuple(sorted(reversed_routes)),
        tuple(sorted(issues)),
    )


def project_flows(log: ProcessLog, *, min_episodes=2, max_records=_LIMIT) -> FlowRun:
    """Summarize explicit synthetic workflow edges, once per route and episode.

    A receipt problem blocks the episode and leaves affected routes unresolved.
    Only unreversed rewards on separate, supplied episodes count toward review.
    """
    if not isinstance(log, ProcessLog) or not log.events:
        raise ContractError("expected_nonempty_process_log")
    if type(min_episodes) is not int or min_episodes < 2:
        raise ContractError("invalid_flow_support")
    if type(max_records) is not int or not 1 <= max_records <= _LIMIT:
        raise ContractError("invalid_flow_limit")
    size = len(log.events) + len(log.relations)
    if (
        size > max_records
        or size + sum(len(e.parent_event_ids) for e in log.events) > max_records
    ):
        raise InputLimitError("flow_record_limit_exceeded")

    layer = log.events[0].layer
    events, relations = defaultdict(list), defaultdict(list)
    by_id = {}
    for event in log.events:
        if (
            event.namespace != _SCOPE
            or event.source_system != "synthetic"
            or event.access_tier != AccessTier.PUBLIC
            or event.layer != layer
            or layer not in {"service", "retail"}
        ):
            raise ContractError("expected_public_synthetic_flow")
        if event.event_type not in _PARENTS or event.episode_id is None:
            raise ContractError("invalid_flow_event")
        events[event.episode_id].append(event)
        by_id[event.event_id] = event
    for relation in log.relations:
        if (
            relation.relation_type != "parent"
            or relation.valid_from
            or relation.valid_to
        ):
            raise ContractError("unsupported_flow_relation")
        relations[by_id[relation.right_id].episode_id].append(relation.relation_id)

    parents = log.parent_graph()
    receipts = Counter(e.provenance_id for e in log.events)
    episodes = tuple(
        _episode(key, events[key], relations[key], parents, by_id, receipts)
        for key in sorted(events)
    )
    counts = defaultdict(lambda: defaultdict(list))
    for episode in episodes:
        for status, edges in (
            ("rewarded", episode.rewarded),
            ("reversed", episode.reversed),
            ("unresolved", episode.referrals if episode.abstentions else ()),
        ):
            for edge in edges:
                counts[edge][status].append(episode.episode_id)
    summaries = []
    for (origin, destination), history in sorted(counts.items()):
        if history["unresolved"]:
            status = "abstain_unresolved"
        elif len(history["rewarded"]) < min_episodes:
            status = "abstain_insufficient_support"
        else:
            status = "human_review"
        summaries.append(
            RouteSummary(
                origin,
                destination,
                tuple(history["rewarded"]),
                tuple(history["reversed"]),
                tuple(history["unresolved"]),
                status,
            )
        )
    return FlowRun(
        _SCOPE, AccessTier.PUBLIC, layer, min_episodes, episodes, tuple(summaries)
    )
