"""Descriptive content reuse within a supplied corpus. No retrieval or hosted models."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from itertools import combinations
from math import comb
import re
from typing import Optional, Protocol
import unicodedata

from coactivity.plugins import Plugin, PluginSpec
from coactivity.schema import (
    SCHEMA_VERSION,
    AccessTier,
    ContractError,
    Event,
    Record,
    TimeKind,
)


class LocalSimilarity(Plugin, Protocol):
    """Explicitly supplied trusted code. Implementations must run locally."""

    def score(self, left: str, right: str) -> float: ...


def _tokens(text):
    if not isinstance(text, str):
        raise ContractError("invalid_content_text")
    return set(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _jaccard(a, b):
    overlap = len(a & b)
    return overlap / (len(a) + len(b) - overlap) if overlap else 0.0


def token_jaccard(left: str, right: str) -> float:
    """Set overlap on normalized, case-folded words. Empty input supplies no match."""
    return _jaccard(_tokens(left), _tokens(right))


@dataclass(frozen=True)
class FingerprintGroup(Record):
    fingerprint: str
    event_ids: tuple[str, ...]
    provenance_ids: tuple[str, ...]
    source_ids: tuple[str, ...]
    independent_source_count: int
    source_prevalence: float
    rarity_weight: float


@dataclass(frozen=True)
class LineageCandidate(Record):
    earlier_event_id: str
    later_event_id: str
    source_ids: tuple[str, str]
    provenance_ids: tuple[str, str]
    method: str
    similarity: float
    status: str = "candidate_only"
    alternatives: tuple[str, ...] = ("common_template", "shared_upstream")


@dataclass(frozen=True)
class ContentRun(Record):
    namespace: Optional[str]
    access_tier: AccessTier
    fingerprinted_sources: int
    fingerprints: tuple[FingerprintGroup, ...]
    lineage: tuple[LineageCandidate, ...]
    excluded_clock_ids: tuple[str, ...]
    min_similarity: float
    plugin: Optional[PluginSpec]


def _prepare_content(events, source_ids, texts):
    rows = list(events)
    if any(not isinstance(e, Event) for e in rows):
        raise ContractError("content_requires_normalized_events")
    rows.sort(key=lambda e: e.event_id)
    if len({e.event_id for e in rows}) != len(rows):
        raise ContractError("duplicate_content_event_id")
    if len({(e.namespace, e.layer, e.access_tier) for e in rows}) > 1:
        raise ContractError("mixed_content_scope")
    tier = rows[0].access_tier if rows else AccessTier.PUBLIC
    if tier == AccessTier.AUTHORIZED_FIRST_PARTY or (
        rows and rows[0].namespace == "first_party"
    ):
        raise ContractError("unsupported_content_tier")
    if not isinstance(source_ids, Mapping) or any(
        not isinstance(source_ids.get(e.event_id), str)
        or not source_ids[e.event_id].strip()
        for e in rows
    ):
        raise ContractError("missing_content_origin")
    if texts is not None and (
        not isinstance(texts, Mapping)
        or any(not isinstance(t, str) for t in texts.values())
    ):
        raise ContractError("invalid_content_text")
    return rows, tier


def _groups(events, sources):
    buckets = defaultdict(list)
    universe = set()
    for event in events:
        if event.payload_fingerprint is not None:
            buckets[event.payload_fingerprint].append(event)
            universe.add(sources[event.event_id])
    groups = []
    for fingerprint, members in sorted(buckets.items()):
        origins = tuple(sorted({sources[e.event_id] for e in members}))
        prevalence = len(origins) / len(universe)
        groups.append(
            FingerprintGroup(
                fingerprint,
                tuple(e.event_id for e in members),
                tuple(e.provenance_id for e in members),
                origins,
                len(origins),
                prevalence,
                1.0 - prevalence,
            )
        )
    return len(universe), tuple(groups)


def _comparable_pairs(timed, texts, max_pairs):
    """Check the union of exact and textual pair families before scoring."""
    by_fingerprint = defaultdict(list)
    with_text = []
    overlap = Counter()
    for event in timed:
        key = event.payload_fingerprint
        if key is not None:
            by_fingerprint[key].append(event)
        if texts is not None and event.event_id in texts:
            with_text.append(event)
            if key is not None:
                overlap[key] += 1
    pairs = comb(len(with_text), 2)
    for key, members in by_fingerprint.items():
        pairs += comb(len(members), 2) - comb(overlap[key], 2)
    if pairs > max_pairs:
        raise ContractError("content_pair_limit_exceeded")
    for members in by_fingerprint.values():
        yield from combinations(members, 2)
    for a, b in combinations(with_text, 2):
        if (
            a.payload_fingerprint is None
            or a.payload_fingerprint != b.payload_fingerprint
        ):
            yield a, b


def content_candidates(
    events: Iterable[Event],
    *,
    source_ids: Mapping[str, str],
    texts: Optional[Mapping[str, str]] = None,
    similarity: Optional[LocalSimilarity] = None,
    min_similarity: float = 0.8,
    max_pairs: int = 100_000,
) -> ContentRun:
    """Group exact fingerprints and emit bounded, strictly time-ordered candidates.

    The caller maps each event ID to a reviewed origin. Copies and mirrors must
    share an origin. Independence is an input assumption. Rarity is descriptive
    and has no p-value interpretation. Text is optional and never returned.
    """
    if type(min_similarity) not in (float, int) or not 0 < min_similarity <= 1:
        raise ContractError("invalid_min_similarity")
    if type(max_pairs) is not int or max_pairs < 0:
        raise ContractError("invalid_pair_limit")
    spec = None
    if similarity is not None:
        spec = getattr(similarity, "spec", None)
        if (
            not isinstance(spec, PluginSpec)
            or spec.schema_version != SCHEMA_VERSION
            or texts is None
        ):
            raise ContractError("invalid_similarity_plugin")

    rows, tier = _prepare_content(events, source_ids, texts)
    count, fingerprints = _groups(rows, source_ids)
    timed = sorted(
        (e for e in rows if e.time_quality.kind == TimeKind.EVENT),
        key=lambda e: (e.event_time, e.event_id),
    )
    edges = []
    for a, b in _comparable_pairs(timed, texts, max_pairs):
        origin = (source_ids[a.event_id], source_ids[b.event_id])
        delta_us = (b.event_time - a.event_time) // timedelta(microseconds=1)
        precision = max(
            a.time_quality.precision_ms or 0, b.time_quality.precision_ms or 0
        )
        if origin[0] == origin[1] or delta_us == 0 or delta_us < precision * 1000:
            continue
        if a.payload_fingerprint and a.payload_fingerprint == b.payload_fingerprint:
            score, method = 1.0, "exact_fingerprint"
        elif texts is not None and a.event_id in texts and b.event_id in texts:
            left, right = texts[a.event_id], texts[b.event_id]
            if similarity is None:
                score, method = token_jaccard(left, right), "token_jaccard"
            else:
                try:
                    score = similarity.score(left, right)
                except Exception:
                    raise ContractError("local_similarity_failed") from None
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ContractError("invalid_similarity_score")
                method = "local_plugin"
            if score < min_similarity:
                continue
        else:
            continue
        edges.append(
            LineageCandidate(
                a.event_id,
                b.event_id,
                origin,
                (a.provenance_id, b.provenance_id),
                method,
                score,
            )
        )
    return ContentRun(
        rows[0].namespace if rows else None,
        tier,
        count,
        fingerprints,
        tuple(edges),
        tuple(e.event_id for e in rows if e.time_quality.kind != TimeKind.EVENT),
        min_similarity,
        spec,
    )
