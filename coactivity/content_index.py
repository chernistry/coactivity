"""Local, bounded content joins with exact verification and optional recall audit."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from datetime import datetime, timedelta
from itertools import combinations
from math import comb
import re

from coactivity.content import (
    FingerprintGroup,
    LineageCandidate,
    _groups,
    _jaccard,
    _prepare_content,
    _tokens,
)
from coactivity.plugins import PluginSpec
from coactivity.schema import (
    SCHEMA_VERSION,
    AccessTier,
    ContractError,
    Event,
    Record,
    TimeKind,
)

_EXACT = "exact_fingerprint"
_TEXT = "token_jaccard"
_MEDIA = "media_hamming64"


@dataclass(frozen=True)
class IndexLimits(Record):
    max_events: int = 100_000
    max_text_chars: int = 4_000_000
    max_pairs: int = 100_000
    max_work: int = 5_000_000

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 0:
                raise ContractError("invalid_content_index_limit")


@dataclass(frozen=True)
class Publication(Record):
    """One origin and representation, retaining all supporting receipts."""

    event_ids: tuple[str, ...]
    provenance_ids: tuple[str, ...]
    source_id: str
    methods: tuple[str, ...]
    first_time: datetime | None
    precision_ms: int
    has_stratum: bool


@dataclass(frozen=True)
class MatchSignal(Record):
    method: str
    similarity: float
    matching_sources: tuple[int, int]
    available_sources: int
    rarity_weight: float
    weighted_similarity: float


@dataclass(frozen=True)
class PriorControl(Record):
    """Distinct earlier third origins matched on topic and template."""

    status: str
    available_sources: int = 0
    matching_sources: int = 0
    match_rate: float | None = None


@dataclass(frozen=True)
class ContentMatch(Record):
    event_ids: tuple[str, str]
    order: str
    signals: tuple[MatchSignal, ...]
    control: PriorControl


@dataclass(frozen=True)
class RecallAudit(Record):
    eligible_pairs: int
    reference_matches: int
    recovered_matches: int
    recall: float | None


@dataclass(frozen=True)
class IndexedContentRun(Record):
    namespace: str | None
    layer: str | None
    access_tier: AccessTier
    fingerprinted_sources: int
    fingerprints: tuple[FingerprintGroup, ...]
    publications: tuple[Publication, ...]
    matches: tuple[ContentMatch, ...]
    lineage: tuple[LineageCandidate, ...]
    excluded_clock_ids: tuple[str, ...]
    min_similarity: float
    max_hamming: int
    media_spec: PluginSpec | None
    limits: IndexLimits
    candidate_pairs: int
    work_units: int
    audit: RecallAudit | None
    method_version: str = "coactivity.content_index/v1"
    warnings: tuple[str, ...] = (
        "descriptive_only",
        "source_independence_assumed",
        "common_template_or_shared_exposure_possible",
    )


@dataclass
class _Input:
    publication: Publication
    fingerprint: str | None
    words: set[str]
    media: int | None
    stratum: tuple[str, str] | None


class _Budget:
    def __init__(self, limits):
        self.limits = limits
        self.pairs = self.work = 0

    def charge(self, units=1):
        self.work += units
        if self.work > self.limits.max_work:
            raise ContractError("content_work_limit_exceeded")


def _publications(rows, sources, texts, media, strata):
    buckets = defaultdict(list)
    for row in rows:
        key = row.event_id
        text, fingerprint = texts.get(key), row.payload_fingerprint
        digest = int(media[key], 16) if key in media else None
        # A perceptual collision alone cannot identify a repeated publication.
        unique = None if fingerprint or (text and text.strip()) else key
        buckets[
            sources[key], fingerprint, text, digest, strata.get(key), unique
        ].append(row)

    result = []
    for (source, fingerprint, text, digest, stratum, _), members in buckets.items():
        reliable = all(e.time_quality.kind == TimeKind.EVENT for e in members)
        if reliable:
            members.sort(key=lambda e: (e.event_time, e.event_id))
        words = _tokens(text) if text else set()
        methods = tuple(
            name
            for name, present in (
                (_EXACT, fingerprint),
                (_TEXT, words),
                (_MEDIA, digest is not None),
            )
            if present
        )
        pub = Publication(
            tuple(e.event_id for e in members),
            tuple(e.provenance_id for e in members),
            source,
            methods,
            members[0].event_time if reliable else None,
            max(e.time_quality.precision_ms or 0 for e in members),
            stratum is not None,
        )
        result.append(_Input(pub, fingerprint, words, digest, stratum))
    return result


def _prefix_length(size, threshold):
    # The minimum overlap k satisfies k / size >= threshold. Compare ratios
    # exactly as in the final score, including rounded float boundaries.
    lo, hi = 1, size
    while lo < hi:
        mid = (lo + hi) // 2
        if mid / size >= threshold:
            hi = mid
        else:
            lo = mid + 1
    return size - lo + 1


def _keys(item, frequency, threshold, radius):
    if item.fingerprint:
        yield _EXACT, item.fingerprint
    if item.words:
        prefix = _prefix_length(len(item.words), threshold)
        ordered = sorted(item.words, key=lambda word: (frequency[word], word))
        for word in ordered[:prefix]:
            yield _TEXT, word
    if item.media is not None:
        # At most r differing bits leave at least one of r+1 blocks unchanged.
        for block in range(radius + 1):
            start = 64 * block // (radius + 1)
            end = 64 * (block + 1) // (radius + 1)
            yield _MEDIA, block, (item.media >> start) & ((1 << (end - start)) - 1)


def _candidates(items, threshold, radius, budget):
    frequency = Counter(word for item in items for word in item.words)
    postings = defaultdict(list)
    for j, item in enumerate(items):
        seen = set()
        for key in _keys(item, frequency, threshold, radius):
            bucket = postings[key]
            budget.charge(1 + len(bucket))
            for i in bucket:
                if (
                    i in seen
                    or items[i].publication.source_id == item.publication.source_id
                ):
                    continue
                seen.add(i)
                budget.pairs += 1
                if budget.pairs > budget.limits.max_pairs:
                    raise ContractError("content_pair_limit_exceeded")
            bucket.append(j)
        for i in sorted(seen):
            yield i, j


def _score(a, b, threshold, radius, budget):
    budget.charge(1 + min(len(a.words), len(b.words)))
    scores = {}
    if a.fingerprint and a.fingerprint == b.fingerprint:
        scores[_EXACT] = 1.0
    if a.words and b.words:
        score = _jaccard(a.words, b.words)
        if score >= threshold:
            scores[_TEXT] = score
    if a.media is not None and b.media is not None:
        distance = bin(a.media ^ b.media).count("1")  # Python 3.9
        if distance <= radius:
            scores[_MEDIA] = 1 - distance / 64
    return scores


def _audit(items, hits, threshold, radius, budget):
    if comb(len(items), 2) > budget.limits.max_pairs:
        raise ContractError("content_audit_pair_limit_exceeded")
    eligible = positives = recovered = 0
    for i, j in combinations(range(len(items)), 2):
        if items[i].publication.source_id == items[j].publication.source_id:
            continue
        eligible += 1
        scores = _score(items[i], items[j], threshold, radius, budget)
        if scores:
            positives += 1
            recovered += hits.get((i, j)) == scores
    return RecallAudit(
        eligible, positives, recovered, recovered / positives if positives else None
    )


def _order(a, b):
    if a.first_time is None or b.first_time is None:
        return "unresolved_clock"
    us = (b.first_time - a.first_time) // timedelta(microseconds=1)
    if us == 0:
        return "tie"
    if abs(us) < max(a.precision_ms, b.precision_ms) * 1000:
        return "unresolved_precision"
    return "before" if us > 0 else "after"


def _controls(items, hits, budget):
    by_stratum = defaultdict(list)
    for i, item in enumerate(items):
        if item.stratum is not None:
            by_stratum[item.stratum].append(i)
    cache = {}

    def control(i, j, method):
        if items[i].stratum is None or items[j].stratum is None:
            return PriorControl("missing_stratum")
        if items[i].stratum != items[j].stratum:
            return PriorControl("different_strata")
        if (j, method) not in cache:
            target = items[j].publication
            available, matching = set(), set()
            for k in by_stratum[items[j].stratum]:
                budget.charge()
                pub = items[k].publication
                if pub.source_id == target.source_id or method not in pub.methods:
                    continue
                if _order(pub, target) != "before":
                    continue
                available.add(pub.source_id)
                if method in hits.get((min(j, k), max(j, k)), ()):
                    matching.add(pub.source_id)
            # Each possible earlier endpoint contributes exactly one matching
            # origin. Dropping it yields the same counts for every such edge.
            n, k = len(available) - 1, len(matching) - 1
            cache[j, method] = (
                PriorControl("matched", n, k, k / n)
                if n
                else PriorControl("no_other_sources")
            )
        return cache[j, method]

    return control


def _evidence(items, hits, budget):
    sources = defaultdict(set)
    neighbors = defaultdict(set)
    for item in items:
        for method in item.publication.methods:
            sources[method].add(item.publication.source_id)
    for (i, j), scores in hits.items():
        for method in scores:
            neighbors[i, method].add(items[j].publication.source_id)
            neighbors[j, method].add(items[i].publication.source_id)

    control = _controls(items, hits, budget)
    matches, edges = [], []
    for (i, j), scores in hits.items():
        a, b = items[i].publication, items[j].publication
        order = _order(a, b)
        if order == "after":
            i, j, a, b, order = j, i, b, a, "before"
        ids = a.event_ids[0], b.event_ids[0]
        signals = []
        for method, score in scores.items():
            counts = (1 + len(neighbors[i, method]), 1 + len(neighbors[j, method]))
            total = len(sources[method])
            weight = 1 - max(counts) / total
            signals.append(
                MatchSignal(method, score, counts, total, weight, score * weight)
            )
        prior = PriorControl("unresolved_order")
        if order == "before":
            primary = signals[0]
            prior = control(i, j, primary.method)
            edges.append(
                LineageCandidate(
                    *ids,
                    (a.source_id, b.source_id),
                    (a.provenance_ids[0], b.provenance_ids[0]),
                    primary.method,
                    primary.similarity,
                )
            )
        matches.append(ContentMatch(ids, order, tuple(signals), prior))
    return tuple(matches), tuple(edges)


def indexed_content_candidates(
    events: Iterable[Event],
    *,
    source_ids: Mapping[str, str],
    texts: Mapping[str, str] | None = None,
    media_hashes: Mapping[str, str] | None = None,
    media_spec: PluginSpec | None = None,
    strata: Mapping[str, tuple[str, str]] | None = None,
    min_similarity: float = 0.8,
    max_hamming: int = 4,
    limits: IndexLimits = IndexLimits(),
    audit: bool = False,
) -> IndexedContentRun:
    """Join supplied public or enriched-public content across reviewed origins.

    Media are local 64-bit perceptual hashes in hexadecimal from one declared
    extractor. Strata are predeclared (topic, template) pairs. No raw text,
    media hashes or stratum labels are emitted. Only resolved occurrence order
    supplies DAG edges. The optional all-pairs audit is for small corpora.
    """
    if type(min_similarity) not in (float, int) or not 0 < min_similarity <= 1:
        raise ContractError("invalid_min_similarity")
    if type(max_hamming) is not int or not 0 <= max_hamming < 64:
        raise ContractError("invalid_content_hamming_radius")
    if not isinstance(limits, IndexLimits) or type(audit) is not bool:
        raise ContractError("invalid_content_index_options")
    rows = []
    for event in events:
        if len(rows) >= limits.max_events:
            raise ContractError("content_event_limit_exceeded")
        rows.append(event)
    ids = {e.event_id for e in rows if isinstance(e, Event)}
    for mapping in (source_ids, texts, media_hashes, strata):
        if mapping is not None and (
            not isinstance(mapping, Mapping)
            or len(mapping) > len(rows)
            or any(key not in ids for key in mapping)
        ):
            raise ContractError("invalid_content_sidecar_scope")
    rows, tier = _prepare_content(rows, source_ids, texts)
    texts, media_hashes, strata = texts or {}, media_hashes or {}, strata or {}
    if sum(map(len, texts.values())) > limits.max_text_chars:
        raise ContractError("content_text_limit_exceeded")
    if (media_hashes or media_spec is not None) and (
        not isinstance(media_spec, PluginSpec)
        or media_spec.schema_version != SCHEMA_VERSION
    ):
        raise ContractError("invalid_content_media_spec")
    if any(
        not isinstance(h, str) or not re.fullmatch("[0-9A-Fa-f]{16}", h)
        for h in media_hashes.values()
    ):
        raise ContractError("invalid_content_media_hash")
    if any(
        not isinstance(value, tuple)
        or len(value) != 2
        or any(not isinstance(s, str) or not s.strip() for s in value)
        for value in strata.values()
    ):
        raise ContractError("invalid_content_stratum")

    count, fingerprints = _groups(rows, source_ids)
    items = _publications(rows, source_ids, texts, media_hashes, strata)
    budget = _Budget(limits)
    hits = {}
    for i, j in _candidates(items, min_similarity, max_hamming, budget):
        scores = _score(items[i], items[j], min_similarity, max_hamming, budget)
        if scores:
            hits[i, j] = scores
    report = _audit(items, hits, min_similarity, max_hamming, budget) if audit else None
    matches, lineage = _evidence(items, hits, budget)
    return IndexedContentRun(
        rows[0].namespace if rows else None,
        rows[0].layer if rows else None,
        tier,
        count,
        fingerprints,
        tuple(item.publication for item in items),
        matches,
        lineage,
        tuple(e.event_id for e in rows if e.time_quality.kind != TimeKind.EVENT),
        min_similarity,
        max_hamming,
        media_spec,
        limits,
        budget.pairs,
        budget.work,
        report,
    )
