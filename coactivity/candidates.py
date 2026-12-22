"""Sparse exact-object temporal discovery, with no confirmatory p-values."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Iterable

from coactivity.ingest import InputLimitError
from coactivity.provenance import stable_id
from coactivity.schema import AccessTier, ContractError, Event, Record


@dataclass(frozen=True)
class CandidateEvidence(Record):
    event_a_id: str
    event_b_id: str
    object_id: str
    lag_seconds: float
    episode_id: str | None


@dataclass(frozen=True)
class CandidatePair(Record):
    candidate_id: str
    actor_a: str
    actor_b: str
    evidence: tuple[CandidateEvidence, ...]
    object_count: int
    episode_count: int
    rarity_score: float

    @property
    def event_ids(self):
        return tuple(sorted({identifier for item in self.evidence for identifier in (item.event_a_id, item.event_b_id)}))


@dataclass(frozen=True)
class CandidateRun(Record):
    pairs: tuple[CandidatePair, ...]
    actors: tuple[str, ...]
    window_seconds: float
    event_count: int
    excluded_time_count: int
    comparisons: int
    object_actor_prevalence: tuple[tuple[str, int], ...]
    warnings: tuple[str, ...]
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC


def _scope(events):
    if any(not isinstance(event, Event) for event in events):
        raise ContractError("candidate_requires_normalized_events")
    contexts = {(event.namespace, event.layer) for event in events}
    if len(contexts) > 1:
        raise ContractError("candidate_requires_one_namespace_and_layer")
    seen = {}
    for event in events:
        if not isinstance(event, Event):
            raise ContractError("candidate_requires_normalized_events")
        if event.event_id in seen:
            raise ContractError("candidate_requires_deduplicated_events")
        seen[event.event_id] = event


def rare_object_scores(events: Iterable[Event]) -> dict[str, float]:
    """Unsmoothed-at-full-prevalence IDF: log((actors+1)/(users+1))."""
    events = tuple(events)
    _scope(events)
    actors = {event.actor_id for event in events}
    users = defaultdict(set)
    for event in events:
        for obj in event.objects:
            users[obj].add(event.actor_id)
    return {obj: math.log((len(actors)+1)/(len(users[obj])+1)) for obj in sorted(users)}


def discover_candidates(events: Iterable[Event], *, window_seconds: float = 300,
                        max_comparisons: int = 500_000, max_candidates: int = 100_000) -> CandidateRun:
    """Join only equal objects inside an inclusive occurrence-time window.

    Large popular objects can still produce a clique. Resource limits raise
    explicitly, never silently filter a searched family. Actor/source/episode
    independence is not inferred by this discovery operation.
    """
    try:
        valid_window = type(window_seconds) in (int, float) and math.isfinite(window_seconds) and window_seconds >= 0
    except OverflowError:
        valid_window = False
    if not valid_window:
        raise ContractError("invalid_window_seconds")
    if any(type(value) is not int or value < 1 for value in (max_comparisons, max_candidates)):
        raise ContractError("invalid_candidate_limits")
    events = tuple(events)
    _scope(events)
    actors = tuple(sorted({event.actor_id for event in events}))
    indices, prevalence = defaultdict(list), defaultdict(set)
    excluded = 0
    for event in events:
        for obj in event.objects:
            prevalence[obj].add(event.actor_id)
            if event.usable_event_time:
                indices[obj].append(event)
        if not event.usable_event_time:
            excluded += 1
    evidence = defaultdict(list)
    comparisons = 0
    for obj, values in sorted(indices.items()):
        values.sort(key=lambda event: (event.event_time, event.actor_id, event.event_id))
        left = 0
        for right, current in enumerate(values):
            while left < right and (current.event_time-values[left].event_time).total_seconds() > window_seconds:
                left += 1
            for previous in values[left:right]:
                comparisons += 1
                if comparisons > max_comparisons:
                    raise InputLimitError("candidate_comparison_limit_exceeded")
                if previous.actor_id == current.actor_id:
                    continue
                a, b = sorted((previous, current), key=lambda event: event.actor_id)
                key = (a.actor_id, b.actor_id)
                if key not in evidence and len(evidence) >= max_candidates:
                    raise InputLimitError("candidate_pair_limit_exceeded")
                evidence[key].append(CandidateEvidence(a.event_id, b.event_id, obj,
                    (a.event_time-b.event_time).total_seconds(),
                    a.episode_id if a.episode_id == b.episode_id else None))
    pairs = []
    for (a, b), records in sorted(evidence.items()):
        records.sort(key=lambda item: (item.object_id, item.event_a_id, item.event_b_id))
        objects = sorted({item.object_id for item in records})
        episodes = {item.episode_id for item in records if item.episode_id is not None}
        namespace = events[0].namespace
        candidate_id = stable_id("pair", {"namespace": namespace, "actors": [a, b]})
        rarity = sum(math.log((len(actors)+1)/(len(prevalence[obj])+1)) for obj in objects)
        pairs.append(CandidatePair(candidate_id, a, b, tuple(records), len(objects), len(episodes), rarity))
    warnings = {"discovery_only", "shared_exposure_and_schedules_not_tested"}
    if excluded:
        warnings.add("unusable_event_times_excluded")
    if any(event.time_quality.kind == "inferred" for event in events):
        warnings.add("inferred_event_times")
    tier = max((e.access_tier for e in events), default=AccessTier.PUBLIC, key=list(AccessTier).index)
    return CandidateRun(tuple(pairs), actors, float(window_seconds), len(events), excluded,
                        comparisons, tuple((obj, len(users)) for obj, users in sorted(prevalence.items())), tuple(sorted(warnings)), events[0].namespace if events else "local", tier)


def window_sensitivity(events: Iterable[Event], windows=(30, 60, 300), **kwargs) -> tuple[CandidateRun, ...]:
    """Descriptive predeclared window sweep; no best-window inference."""
    events = tuple(events)
    if not isinstance(windows, (list, tuple)) or not windows:
        raise ContractError("windows_must_be_nonempty_sequence")
    if len(windows) > 100:
        raise InputLimitError("window_family_limit_exceeded")
    return tuple(discover_candidates(events, window_seconds=window, **kwargs) for window in windows)
