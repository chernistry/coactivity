"""Prespecified contiguous motifs under slot-constrained episode permutations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import islice, permutations as arrangements, product

import numpy as np

from coactivity._reference import (
    InputScope,
    bounded_integer,
    check_work,
    exact_size,
    reference_budget,
    sampling_parameters,
)
from coactivity._version import __version__
from coactivity.core.stats_utils import by_fdr
from coactivity.interchange import _check_access
from coactivity.provenance import ProvenanceRecord, content_hash, make_record, stable_id
from coactivity.schema import (
    AccessTier,
    ClaimCeiling,
    ContractError,
    Event,
    EvidenceResult,
    NullModel,
    Record,
    SearchContext,
    Support,
    TimeKind,
    _label,
)


@dataclass(frozen=True)
class MotifIssue(Record):
    episode_id: str | None
    reason: str
    namespace: str
    access_tier: AccessTier


@dataclass(frozen=True)
class MotifRun(Record):
    results: tuple[EvidenceResult, ...]
    issues: tuple[MotifIssue, ...]
    method: str
    family_size: int
    complete_episodes: int
    design_hash: str
    snapshot: ProvenanceRecord
    namespace: str
    access_tier: AccessTier


def _bounded(items, name, cap):
    if isinstance(items, (Mapping, str, bytes)):
        raise ContractError(f"invalid_{name}")
    try:
        values = tuple(islice(items, cap + 1))
    except TypeError:
        raise ContractError(f"invalid_{name}") from None
    if len(values) > cap:
        raise ContractError(f"{name}_limit_exceeded")
    return values


def _labels(items, name, cap):
    if isinstance(items, Set):
        raise ContractError(f"unordered_{name}")
    return tuple(_label(x, name) for x in _bounded(items, name, cap))


def _design(patterns, episode_slots):
    family = tuple(
        sorted(_labels(p, "motif", 8) for p in _bounded(patterns, "patterns", 128))
    )
    if not family or any(len(p) < 2 for p in family) or len(set(family)) != len(family):
        raise ContractError("expected_unique_prespecified_motifs")
    if not isinstance(episode_slots, Mapping) or not 1 <= len(episode_slots) <= 4096:
        raise ContractError("invalid_episode_slots")
    slots = {}
    total = 0
    for key, values in episode_slots.items():
        episode = _label(key, "episode_id")
        block_ids = _labels(values, "slot_block", 256)
        total += len(block_ids)
        if not block_ids or total > 10_000:
            raise ContractError("invalid_episode_slot_count")
        slots[episode] = block_ids
    return family, dict(sorted(slots.items()))


def _panel(events, slots, complete, max_access):
    try:
        limit = AccessTier(max_access)
    except ValueError:
        raise ContractError("invalid_access_limit") from None
    rows = _bounded(events, "events", 10_000)
    scope = InputScope("motifs_require_one_namespace_layer_and_source")
    grouped = defaultdict(list)
    identifiers = set()
    reasons = []
    if not complete:
        reasons.append((None, "incomplete_coverage"))
    for e in rows:
        if not isinstance(e, Event):
            raise ContractError("motifs_require_normalized_events")
        scope.include(e)
        _check_access(e, limit)
        if e.event_id in identifiers:
            raise ContractError("motifs_require_unique_event_ids")
        identifiers.add(e.event_id)
        if e.episode_id is None:
            reasons.append((None, "unassigned_event"))
        elif e.episode_id not in slots:
            raise ContractError("undeclared_motif_episode")
        else:
            grouped[e.episode_id].append(e)
    panel = []
    for episode, blocks in slots.items():
        group = grouped[episode]
        if len(group) != len(blocks):
            reasons.append((episode, "slot_count_mismatch"))
            continue
        if any(
            e.time_quality.kind != TimeKind.EVENT or e.time_quality.precision_ms is None
            for e in group
        ):
            reasons.append((episode, "missing_or_unusable_clock"))
            continue
        group.sort(key=lambda e: e.event_time)
        if any(
            (b.event_time - a.event_time) // timedelta(microseconds=1)
            <= max(a.time_quality.precision_ms, b.time_quality.precision_ms) * 1000
            for a, b in zip(group, group[1:])
        ):
            reasons.append((episode, "ambiguous_order"))
            continue
        panel.append(tuple(group))
    issues = tuple(
        MotifIssue(key, reason, scope.namespace, scope.access_tier)
        for key, reason in reasons
    )
    return tuple(sorted(rows, key=lambda e: e.event_id)), scope, panel, issues


def _blocks(slots):
    blocks = []
    offset = 0
    for schedule in slots.values():
        groups = defaultdict(list)
        for i, key in enumerate(schedule):
            groups[key].append(offset + i)
        blocks.extend(tuple(group) for group in groups.values() if len(group) > 1)
        offset += len(schedule)
    return blocks


def _reference(labels, blocks, exact, size, seed):
    trial = list(labels)
    if exact:
        assignments = product(*(arrangements(block) for block in blocks))
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        assignments = (
            (rng.permutation(block).tolist() for block in blocks) for _ in range(size)
        )
    for assignment in assignments:
        for targets, sources in zip(blocks, assignment):
            for i, j in zip(targets, sources):
                trial[i] = labels[j]
        yield trial


def _score(labels, segments, pattern, witnesses=None):
    width = len(pattern)
    support = 0
    for start, stop in segments:
        for pos in range(start, stop - width + 1):
            if tuple(labels[pos : pos + width]) == pattern:
                support += 1
                if witnesses is not None:
                    witnesses.extend(range(pos, pos + width))
                break
    return support


def motif_run(
    events: Iterable[Event],
    patterns: Iterable[tuple[str, ...]],
    *,
    episode_slots: Mapping[str, Iterable[str]],
    coverage_complete: bool,
    min_episodes: int = 2,
    permutations: int = 999,
    random_state: int = 0,
    exact_limit: int = 40_320,
    max_null_work: int = 20_000_000,
    max_access: AccessTier = AccessTier.PUBLIC,
) -> MotifRun:
    """Test a complete predeclared family, once per eligible episode.

    Equal slot labels permit exchange of event types within an episode.
    Assign them before observing the sequences. The submitted event panel
    must be complete. See docs/motifs.md for the null and abstention rules.
    """
    budget, limit, maximum = reference_budget(permutations, exact_limit, max_null_work)
    minimum = bounded_integer(min_episodes, "min_episodes", 4096, minimum=2)
    seed = bounded_integer(random_state, "random_state", 2**64 - 1, minimum=0)
    if type(coverage_complete) is not bool:
        raise ContractError("invalid_coverage_complete")
    family, slots = _design(patterns, episode_slots)
    rows, scope, panel, issues = _panel(events, slots, coverage_complete, max_access)
    digest = content_hash(
        dict(
            patterns=family,
            episode_slots=slots,
            coverage_complete=coverage_complete,
            min_episodes=minimum,
        )
    )
    flat = [e for episode in panel for e in episode]
    labels = [e.event_type for e in flat]
    segments = []
    offset = 0
    for episode in panel:
        segments.append((offset, offset + len(episode)))
        offset += len(episode)
    opportunities = [
        sum(end - start >= len(p) for start, end in segments) for p in family
    ]
    testable = [not issues and n >= minimum for n in opportunities]
    method = "not_tested"
    trials = 0
    observed = [None] * len(family)
    witnesses = [[] for _ in family]
    hits = [0] * len(family)
    sums = [0] * len(family)
    varied = [False] * len(family)
    if any(testable):
        blocks = _blocks(slots)
        denominator = exact_size((len(group) for group in blocks), limit)
        exact = denominator is not None
        method = "exact" if exact else "monte_carlo"
        trials = denominator if exact else budget
        active = [i for i, ok in enumerate(testable) if ok]
        work = len(flat) + sum(
            1 + len(family[i]) * max(0, b - a - len(family[i]) + 1)
            for i in active
            for a, b in segments
        )
        check_work((trials + 1) * work, maximum)
        for i in active:
            observed[i] = _score(labels, segments, family[i], witnesses[i])
        for trial in _reference(labels, blocks, exact, trials, seed):
            for i in active:
                value = _score(trial, segments, family[i])
                hits[i] += value >= observed[i]
                sums[i] += value
                varied[i] |= value != observed[i]
    add = int(method == "monte_carlo")
    probs = [
        (hits[i] + add) / (trials + add) if ok else 1.0 for i, ok in enumerate(testable)
    ]
    adjusted = by_fdr(probs)
    search = SearchContext(
        discovery_or_confirmation="confirmation",
        features_tested=("contiguous_event_types_per_episode",),
        candidates_tested=len(family),
        correction="by",
    )
    snapshot = make_record(
        "accepted_event_snapshot", {}, [], rows, access_tier=scope.access_tier
    )
    created = max(
        (e.observed_time for e in rows),
        default=datetime(1970, 1, 1, tzinfo=timezone.utc),
    )
    results = []
    for i, p in enumerate(family):
        ok = testable[i]
        status = (
            "tested"
            if ok
            else ("incomplete_panel" if issues else "insufficient_opportunities")
        )
        warnings = ["shared_workflow_is_an_alternative"]
        if not ok:
            warnings.append(status)
        elif not varied[i]:
            warnings.append(
                "constant_reference"
                if method == "exact"
                else "sampled_support_unchanged"
            )
        parameters = sampling_parameters(
            method if ok else "not_tested", trials, hits[i], seed
        )
        parameters.update(
            status=status,
            pattern=p,
            opportunities=opportunities[i],
            min_episodes=minimum,
            expected_support=sums[i] / trials if ok else None,
            design_hash=digest,
            family="all_prespecified_patterns",
            experimental=True,
        )
        model = NullModel(
            "within_episode_slot_permutations" if ok else "not_tested",
            parameters,
            (
                "episode_membership",
                "chronological_slots",
                "type_counts_per_episode_and_block",
            ),
            (
                "fully_observed_episodes",
                "patterns_and_slot_constraints_prespecified",
                "joint_invariance_under_within_block_type_permutations",
            ),
        )
        evidence = [flat[j] for j in witnesses[i]]
        data = dict(
            capability_id="CAP-MOTIF",
            candidate_id=stable_id("motif", dict(namespace=scope.namespace, pattern=p)),
            claim_ceiling=ClaimCeiling.ALIGNMENT if observed[i] else ClaimCeiling.NONE,
            support=Support(
                events=len(evidence),
                episodes=observed[i] or 0,
                actors=len({e.actor_id for e in evidence}),
            ),
            event_ids=tuple(e.event_id for e in evidence),
            estimate=observed[i],
            effect_size=observed[i] - sums[i] / trials if ok else None,
            p_value=probs[i] if ok else None,
            q_value=float(adjusted[i]) if ok else None,
            deterministic_seed=seed if ok and add else None,
            null_model=model,
            search_context=search,
            warnings=tuple(warnings),
            provenance_ids=(snapshot.provenance_id,),
            namespace=scope.namespace,
            access_tier=scope.access_tier,
            created_at=created,
            software_version=__version__,
        )
        results.append(EvidenceResult(result_id=stable_id("result", data), **data))
    return MotifRun(
        tuple(results),
        issues,
        method,
        len(family),
        len(panel),
        digest,
        snapshot,
        scope.namespace,
        scope.access_tier,
    )
