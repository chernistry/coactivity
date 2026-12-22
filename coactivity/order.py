"""Pairwise first-event order within externally defined episodes."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import combinations
from typing import Optional

import numpy as np
from scipy.stats import binom

from coactivity._reference import InputScope, PairTestRecord, _field, _key
from coactivity.core.stats_utils import (
    adjust_fdr,
    validate_fdr_method,
    validate_integer,
)
from coactivity.schema import (
    AccessTier,
    ContractError,
    Record,
    TimeKind,
    TimeQuality,
    utc_timestamp,
)


@dataclass(frozen=True)
class OrderEvidence(Record):
    episode_id: str
    event_a_id: str
    event_b_id: str
    ordering: str
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC


@dataclass(frozen=True)
class OrderResult(PairTestRecord):
    """One unordered pair. x counts episodes in which actor_a was first."""

    actor_a: str
    actor_b: str
    support: int
    n_ties: int
    duplicate_count: int
    x: int
    consistency: Optional[float]
    expected_null: Optional[float]
    pvalue: Optional[float]
    qvalue: Optional[float]
    evidence: tuple[OrderEvidence, ...]
    status: str
    warnings: tuple[str, ...]
    family_size: int
    fdr_method: str
    min_support: int
    null: str = "independent_fair_order"
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC

    def __post_init__(self):
        self._record_test(
            feature="first_event_order",
            parameters=dict(
                method="exact_two_sided_binomial",
                x=self.x,
                n=self.support,
                probability_a_first=0.5,
                n_ties=self.n_ties,
                min_support=self.min_support,
                family="all_pairs_reaching_untied_minimum",
            ),
            preserves=("pair_episode_membership", "untied_support"),
            assumptions=(
                "episodes_defined_before_order_inspection",
                "independent_fair_signs_given_eligibility",
            ),
        )

    @property
    def event_ids(self) -> tuple[str, ...]:
        return tuple(key for e in self.evidence for key in (e.event_a_id, e.event_b_id))


@dataclass(frozen=True)
class OrderRun(Record):
    pairs: tuple[OrderResult, ...]
    n_events: int
    n_missing_episode: int
    n_unusable_time: int
    duplicate_count: int
    candidate_pairs: int
    family_size: int
    warnings: tuple[str, ...]
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC


@dataclass(frozen=True)
class _Arrival:
    event_time: datetime
    event_id: str
    precision_ms: int
    inferred: bool


@dataclass(frozen=True)
class _Panel:
    episodes: dict[str, dict[str, _Arrival]]
    repeats: Counter
    n_events: int
    n_missing_episode: int
    n_unusable_time: int
    warnings: tuple[str, ...]
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC


def _prepare(events: Iterable) -> _Panel:
    """Keep one earliest usable observation per episode and actor."""
    episodes = defaultdict(dict)
    repeats = Counter()
    n_events = missing = unusable = 0
    warnings = set()
    scope = InputScope("order_requires_one_namespace_layer_and_source")
    seen = {}
    for event in events:
        n_events += 1
        scope.include(event)
        episode = _field(event, "episode_id")
        if episode is not None:
            episode = _key(event, "episode_id")
        actor = _key(event, "actor_id")
        key = _key(event, "event_id")
        quality = _field(event, "time_quality")
        if isinstance(quality, Mapping):
            try:
                quality = TimeQuality(**quality)
            except TypeError:
                raise ContractError("invalid_time_quality") from None
        if not isinstance(quality, TimeQuality):
            raise ContractError("invalid_time_quality")
        clock = utc_timestamp(_field(event, "event_time"), nullable=True)
        identity = (episode, actor, clock, quality)
        if seen.setdefault(key, identity) != identity:
            raise ContractError("ambiguous_event_id")
        if episode is None:
            missing += 1
            warnings.add("missing_episode")
            continue
        if clock is None or quality.kind in (TimeKind.UNKNOWN, TimeKind.BATCH):
            unusable += 1
            warnings.add("unusable_event_time")
            if quality.kind == TimeKind.BATCH:
                warnings.add("batch_time_excluded")
            continue
        arrival = _Arrival(
            clock, key, quality.precision_ms or 0, quality.kind == TimeKind.INFERRED
        )
        previous = episodes[episode].get(actor)
        if previous is not None:
            repeats[episode, actor] += 1
            if (clock, key) >= (previous.event_time, previous.event_id):
                continue
        episodes[episode][actor] = arrival
    return _Panel(
        dict(episodes),
        repeats,
        n_events,
        missing,
        unusable,
        tuple(sorted(warnings)),
        scope.namespace,
        scope.access_tier,
    )


def _ordering(delta: timedelta, precision_ms: int) -> str:
    """Compare A minus B using integer microseconds, also for long intervals."""
    distance = abs(delta) // timedelta(microseconds=1)
    if distance == 0 or distance < precision_ms * 1000:
        return "tie"
    return "a_first" if delta < timedelta(0) else "b_first"


def _pair_evidence(panel: _Panel, max_comparisons):
    maximum = validate_integer(max_comparisons, "max_comparisons", minimum=1)
    sizes = (len(participants) for participants in panel.episodes.values())
    if sum(size * (size - 1) // 2 for size in sizes) > maximum:
        raise ContractError("order_comparison_limit_exceeded")
    pairs = defaultdict(list)
    for episode, participants in sorted(panel.episodes.items()):
        for a, b in combinations(sorted(participants), 2):
            first, second = participants[a], participants[b]
            ordering = _ordering(
                first.event_time - second.event_time,
                max(first.precision_ms, second.precision_ms),
            )
            pairs[a, b].append(
                OrderEvidence(
                    episode,
                    first.event_id,
                    second.event_id,
                    ordering,
                    panel.namespace,
                    panel.access_tier,
                )
            )
    return pairs


def _pair_details(panel: _Panel, actors, evidence):
    warnings = set(panel.warnings)
    duplicates = 0
    for item in evidence:
        for actor in actors:
            duplicates += panel.repeats[item.episode_id, actor]
            event = panel.episodes[item.episode_id][actor]
            if event.inferred:
                warnings.add("inferred_event_time")
            if event.precision_ms:
                warnings.add("finite_time_precision")
    x = sum(item.ordering == "a_first" for item in evidence)
    ties = sum(item.ordering == "tie" for item in evidence)
    if ties:
        warnings.add("tied_times")
    return x, len(evidence) - ties, ties, duplicates, warnings


def _analyze(panel: _Panel, actors, evidence, minimum, method) -> OrderResult:
    x, n, ties, duplicates, warnings = _pair_details(panel, actors, evidence)
    consistency = expectation = pvalue = None
    status = "ties_only"
    if n:
        consistency = max(x, n - x) / n
        # E|2X - n| = n P(Binomial(n-1, 1/2) = floor((n-1)/2)).
        expectation = 0.5 + 0.5 * float(binom.pmf((n - 1) // 2, n - 1, 0.5))
        status = "tested" if n >= minimum else "insufficient_support"
        if n == 1:
            status = "uninformative"
            warnings.add("single_untied_episode")
        if n >= minimum:
            # Symmetry gives the exact two-sided tail, including the observation.
            pvalue = min(1.0, 2.0 * float(binom.cdf(min(x, n - x), n, 0.5)))
            if pvalue == 0.0:
                pvalue = float(np.nextafter(0.0, 1.0))
                warnings.add("pvalue_at_float_floor")
    return OrderResult(
        *actors,
        n,
        ties,
        duplicates,
        x,
        consistency,
        expectation,
        pvalue,
        None,
        tuple(evidence),
        status,
        tuple(sorted(warnings)),
        0,
        method,
        minimum,
        namespace=panel.namespace,
        access_tier=panel.access_tier,
    )


def _adjust(pairs, method):
    pvalues = np.array([pair.pvalue for pair in pairs], dtype=float)
    qvalues = adjust_fdr(pvalues, method)
    family = int(np.isfinite(pvalues).sum())
    adjusted = tuple(
        replace(pair, family_size=family, qvalue=float(q) if np.isfinite(q) else None)
        for pair, q in zip(pairs, qvalues)
    )
    return adjusted, family


def order_run(
    events: Iterable,
    *,
    min_support: int = 2,
    fdr_method: str = "by",
    max_comparisons: int = 500_000,
) -> OrderRun:
    """Test independent fair signs conditional on untied episode membership.

    Supply one namespace, layer and source. Only event and inferred occurrence
    clocks are eligible. Every pair with at least min_support untied episodes
    enters one adjustment, including pairs with balanced order. See docs/order.md.
    """
    minimum = validate_integer(min_support, "min_support", minimum=1)
    method = validate_fdr_method(fdr_method)
    panel = _prepare(events)
    evidence = _pair_evidence(panel, max_comparisons)
    pairs, family = _adjust(
        [
            _analyze(panel, actors, evidence[actors], minimum, method)
            for actors in sorted(evidence)
        ],
        method,
    )
    return OrderRun(
        pairs,
        panel.n_events,
        panel.n_missing_episode,
        panel.n_unusable_time,
        sum(panel.repeats.values()),
        len(pairs),
        family,
        panel.warnings,
        panel.namespace,
        panel.access_tier,
    )


def order_consistency(
    events: Iterable,
    *,
    min_support: int = 2,
    fdr_method: str = "by",
    max_comparisons: int = 500_000,
) -> tuple[OrderResult, ...]:
    """Return the ordered pair records from :func:`order_run`."""
    return order_run(
        events,
        min_support=min_support,
        fdr_method=fdr_method,
        max_comparisons=max_comparisons,
    ).pairs
