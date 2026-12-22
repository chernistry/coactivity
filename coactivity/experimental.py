"""Explicitly opted-in descriptive evolution and sequence diagnostics.

No p-values or recovery guarantees are attached to these exploratory scans.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import math

from coactivity.ingest import InputLimitError
from coactivity.provenance import stable_id
from coactivity.schema import AccessTier, ContractError, Event, Record


@dataclass(frozen=True)
class GroupTransition(Record):
    period_from: str
    period_to: str
    group_from: tuple[str, ...]
    group_to: tuple[str, ...]
    jaccard: float
    kind: str
    warnings: tuple[str, ...] = ("descriptive_membership_overlap", "partition_uncertainty_unmeasured")


def group_evolution(periods, *, min_jaccard=0.5, max_comparisons=100_000):
    """Compare caller-ordered partitions; overlapping groups are permitted."""
    if type(min_jaccard) not in (float, int) or not math.isfinite(min_jaccard) or not 0 < min_jaccard <= 1:
        raise ContractError("invalid_jaccard_threshold")
    if type(max_comparisons) is not int or max_comparisons < 1:
        raise ContractError("invalid_transition_limit")
    if not isinstance(periods, Mapping):
        raise ContractError("periods_require_ordered_mapping")
    entries = list(periods.items())
    if any(not isinstance(label, str) for label, _ in entries):
        raise ContractError("invalid_period_label")
    normalized = []
    for label, groups in entries:
        checked = set()
        for group in groups:
            if isinstance(group, str):
                raise ContractError("invalid_group")
            group = tuple(group)
            if not group or any(not isinstance(actor, str) or not actor for actor in group):
                raise ContractError("invalid_group")
            group = tuple(sorted(set(group)))
            checked.add(group)
        normalized.append((label, sorted(checked)))
    work = sum(len(a[1])*len(b[1]) for a, b in zip(normalized, normalized[1:]))
    if work > max_comparisons:
        raise InputLimitError("transition_comparison_limit_exceeded")
    result = []
    for (before, left), (after, right) in zip(normalized, normalized[1:]):
        matches = [(a, b, len(set(a)&set(b))/len(set(a)|set(b))) for a in left for b in right]
        matches = [entry for entry in matches if entry[2] >= min_jaccard]
        outgoing, incoming = Counter(a for a, _, _ in matches), Counter(b for _, b, _ in matches)
        for a, b, score in matches:
            kind = "split_merge" if outgoing[a] > 1 and incoming[b] > 1 else "split" if outgoing[a] > 1 else "merge" if incoming[b] > 1 else "persist"
            result.append(GroupTransition(before, after, a, b, score, kind))
    return tuple(result)


@dataclass(frozen=True)
class RoleSummary(Record):
    actor_id: str
    episodes: int
    first_credit: float
    last_credit: float
    median_offset_seconds: float
    event_ids: tuple[str, ...]
    namespace: str
    access_tier: AccessTier
    warnings: tuple[str, ...] = ("roles_relative_to_observed_participants", "missing_participants_can_change_roles")


def _scope(events):
    """An excluded observation can still affect the interpretation of a result."""
    if any(not isinstance(event, Event) for event in events):
        raise ContractError("expected_normalized_events")
    if len({event.namespace for event in events}) > 1:
        raise ContractError("one_namespace_required")
    tier = max((event.access_tier for event in events), default=AccessTier.PUBLIC, key=list(AccessTier).index)
    return (events[0].namespace if events else "local"), tier


def role_summary(events):
    """First/last participation credits, sharing a credit among tied actors."""
    from statistics import median
    from coactivity.order import _ordering, _prepare
    events = tuple(events)
    namespace, tier = _scope(events)
    panel = _prepare(events)
    # _prepare validates scope, event IDs and clocks. The order statistic
    # uses first arrivals only. Here a returning actor can also be last.
    by_episode = defaultdict(list)
    for event in events:
        if event.episode_id is not None and event.usable_event_time:
            by_episode[event.episode_id].append(event)
    offsets, identifiers = defaultdict(list), defaultdict(set)
    first, last = Counter(), Counter()
    for episode, members in panel.episodes.items():
        if len(members) < 2:
            continue
        rows = by_episode[episode]
        start = min(e.event_time for e in rows)
        end = max(e.event_time for e in rows)
        for endpoint, credits in ((start, first), (end, last)):
            precision = max(e.time_quality.precision_ms or 0 for e in rows if e.event_time == endpoint)
            actors = {
                e.actor_id for e in rows
                if _ordering(e.event_time - endpoint, max(precision, e.time_quality.precision_ms or 0)) == "tie"
            }
            for actor in actors:
                credits[actor] += 1 / len(actors)
        for actor, value in members.items():
            offsets[actor].append((value.event_time - start).total_seconds())
        for event in rows:
            identifiers[event.actor_id].add(event.event_id)
    warnings = {"roles_relative_to_observed_participants", "missing_participants_can_change_roles",
                "singleton_episodes_excluded", *panel.warnings}
    if any(e.time_quality.precision_ms for e in events):
        warnings.add("finite_time_precision")
    if any(e.time_quality.kind == "inferred" for e in events):
        warnings.add("inferred_event_times")
    return tuple(RoleSummary(actor, len(values), first[actor], last[actor],
        float(median(values)), tuple(sorted(identifiers[actor])), namespace, tier, tuple(sorted(warnings)))
        for actor, values in sorted(offsets.items()))


@dataclass(frozen=True)
class SequenceMotif(Record):
    motif_id: str
    event_types: tuple[str, ...]
    episode_ids: tuple[str, ...]
    event_ids: tuple[str, ...]
    namespace: str
    access_tier: AccessTier
    warnings: tuple[str, ...] = ("exploratory_sequence_scan", "workflow_templates_are_alternatives", "selection_adjusted_significance_unavailable")


def sequence_motifs(events, *, length=2, min_support=2, max_windows=100_000):
    """Contiguous episode event-type motifs. Ambiguous tied episodes are skipped."""
    from coactivity.order import _ordering
    if any(type(value) is not int or value < 1 for value in (length, min_support, max_windows)) or length > 8:
        raise ContractError("invalid_motif_limits")
    events = tuple(events)
    if any(not isinstance(event, Event) for event in events):
        raise ContractError("motifs_require_normalized_events")
    if len({(event.namespace, event.layer, event.source_system) for event in events}) > 1:
        raise ContractError("motifs_require_one_namespace_layer_and_source")
    if len({event.event_id for event in events}) != len(events):
        raise ContractError("motifs_require_unique_event_ids")
    namespace, tier = _scope(events)
    # Missing positions break contiguity even when both neighbours have precise clocks.
    incomplete = {event.episode_id for event in events if not event.usable_event_time}
    episodes = defaultdict(list)
    for event in events:
        if event.episode_id is not None and event.episode_id not in incomplete:
            episodes[event.episode_id].append(event)
    patterns = defaultdict(lambda: defaultdict(set))
    windows = 0
    for episode, values in sorted(episodes.items()):
        values.sort(key=lambda event: (event.event_time, event.event_id))
        if any(_ordering(a.event_time-b.event_time, max(a.time_quality.precision_ms or 0, b.time_quality.precision_ms or 0)) == "tie"
               for a, b in zip(values, values[1:])):
            continue
        for start in range(max(0, len(values)-length+1)):
            windows += 1
            if windows > max_windows:
                raise InputLimitError("motif_window_limit_exceeded")
            selected = values[start:start+length]
            patterns[tuple(event.event_type for event in selected)][episode].update(event.event_id for event in selected)
    warnings = ("exploratory_sequence_scan", "workflow_templates_are_alternatives", "selection_adjusted_significance_unavailable", "missing_and_ambiguous_episodes_excluded")
    if any(event.time_quality.kind == "inferred" for event in events):
        warnings += ("inferred_event_times",)
    return tuple(SequenceMotif(stable_id("motif", {"namespace": namespace, "pattern": pattern}), pattern, tuple(sorted(support)),
        tuple(sorted({key for ids in support.values() for key in ids})), namespace, tier, warnings)
        for pattern, support in sorted(patterns.items()) if len(support) >= min_support)


def source_concentration(events):
    """Descriptive source shares; source labels do not prove independent origins."""
    events = tuple(events)
    namespace, tier = _scope(events)
    counts = Counter(event.source_system for event in events)
    total = sum(counts.values())
    return {"namespace": namespace, "access_tier": tier, "sources": dict(sorted(counts.items())), "herfindahl": sum((n/total)**2 for n in counts.values()) if total else None,
            "warnings": ["source_labels_do_not_establish_independence"]}
