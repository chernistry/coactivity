"""Exact elapsed-time matching for predeclared pairs and windows."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from itertools import islice, product
from math import prod

from coactivity._reference import bounded_integer, check_work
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
    utc_timestamp,
)

_US = timedelta(microseconds=1)


@dataclass(frozen=True)
class WindowRun(Record):
    """One exact reference family. Results are ordered by pair, then width."""

    results: tuple[EvidenceResult, ...]
    family_size: int
    periods: int
    access_tier: AccessTier
    # Each omission records an event identifier and a reason.
    omissions: tuple[tuple[str, str], ...]
    snapshot: ProvenanceRecord


def _bounded(items, name, limit):
    if isinstance(items, (str, bytes, Mapping)):
        raise ContractError(f"invalid_{name}")
    try:
        values = tuple(islice(items, limit + 1))
    except TypeError:
        raise ContractError(f"invalid_{name}") from None
    if len(values) > limit:
        raise ContractError(f"{name}_limit_exceeded")
    return values


def _width(seconds):
    if type(seconds) not in (int, float) or not 0 <= seconds <= 10**11:
        raise ContractError("invalid_window_seconds")
    ticks = Fraction(str(seconds)) * 1_000_000
    if ticks.denominator != 1:
        raise ContractError("window_requires_microsecond_precision")
    return int(ticks)


def _family(pairs, windows):
    widths = tuple(sorted(_width(w) for w in _bounded(windows, "windows", 100)))
    actors = []
    for pair in _bounded(pairs, "pairs", 1000):
        labels = _bounded(pair, "pair", 2)
        if len(labels) != 2:
            raise ContractError("expected_distinct_actor_pair")
        ordered = tuple(sorted(_label(x, "actor_id") for x in labels))
        if ordered[0] == ordered[1]:
            raise ContractError("expected_distinct_actor_pair")
        actors.append(ordered)
    if not actors or not widths:
        raise ContractError("empty_window_family")
    if len(set(actors)) != len(actors) or len(set(widths)) != len(widths):
        raise ContractError("duplicate_pair_or_window")
    if len(actors) * len(widths) > 10_000:
        raise ContractError("window_family_limit_exceeded")
    return tuple(sorted(actors)), widths


def _matches(left, right, width):
    """Maximum one-to-one cardinality on two sorted linear time axes."""
    i = j = total = 0
    while i < len(left) and j < len(right):
        if left[i] + width < right[j]:
            i += 1
        elif right[j] + width < left[i]:
            j += 1
        else:
            total += 1
            i += 1
            j += 1
    return total


def _orbit(left, right, width, period, periods):
    observed = _matches(left, right, width)
    # Include the identity, even when other shifts give identical schedules.
    hits, total = 1, observed
    horizon = period * periods
    for shift in range(1, periods):
        offset = shift * period
        split = bisect_left(right, horizon - offset)
        rotated = [t + offset - horizon for t in right[split:]]
        rotated.extend(t + offset for t in right[:split])
        score = _matches(left, rotated, width)
        hits += int(score >= observed)
        total += score
    return observed, total, hits


def _stratified_orbit(left, right, width, period, lengths):
    # A rotation never carries activity across an external regime boundary.
    # Match on the original linear axis, including pairs near a boundary.
    blocks = []
    origin = 0
    for size in lengths:
        stop = origin + size * period
        block = right[bisect_left(right, origin) : bisect_left(right, stop)]
        blocks.append((origin, size * period, block))
        origin = stop
    observed = _matches(left, right, width)
    hits = total = 0
    for shifts in product(*(range(size) for size in lengths)):
        rotated = []
        for shift, (origin, span, block) in zip(shifts, blocks):
            offset = shift * period
            cut = bisect_left(block, origin + span - offset)
            rotated.extend(x + offset - span for x in block[cut:])
            rotated.extend(x + offset for x in block[:cut])
        score = _matches(left, rotated, width)
        hits += int(score >= observed)
        total += score
    return observed, total, hits


@dataclass(frozen=True)
class Sensitivity(Record):
    candidate_id: str
    widths_seconds: tuple[float, ...]
    effect_curve: tuple
    adjusted_curve: tuple
    result_ids: tuple[str, ...]
    conclusion: str
    alpha: float
    namespace: str
    access_tier: AccessTier


def sensitivity(run, *, alpha=0.05):
    """Require positive effect and adjusted support at every declared scale."""
    if (
        not isinstance(run, WindowRun)
        or type(alpha) not in (int, float)
        or not 0 < alpha < 1
    ):
        raise ContractError("invalid_sensitivity_design")
    by_pair = {}
    for result in run.results:
        by_pair.setdefault(result.candidate_id, []).append(result)
    out = []
    for key, cells in sorted(by_pair.items()):
        widths = tuple(c.null_model.parameters["window_us"] / 1_000_000 for c in cells)
        if (
            widths != cells[0].search_context.windows_tested
            or len(run.results) != run.family_size
        ):
            raise ContractError("incomplete_window_family")
        effects = tuple(c.effect_size for c in cells)
        adjusted = tuple(c.q_value for c in cells)
        supported = [
            q is not None and q <= alpha and effect > 0
            for q, effect in zip(adjusted, effects)
        ]
        status = (
            "insufficient"
            if len(cells) < 2 or None in adjusted
            else "stable"
            if all(supported)
            else "scale_dependent"
            if any(supported)
            else "unsupported"
        )
        out.append(
            Sensitivity(
                key,
                widths,
                effects,
                adjusted,
                tuple(c.result_id for c in cells),
                status,
                alpha,
                cells[0].namespace,
                run.access_tier,
            )
        )
    return tuple(out)


def _panel(events, actors, start, stop, max_access):
    events = _bounded(events, "events", 100_000)
    try:
        limit = AccessTier(max_access)
    except ValueError:
        raise ContractError("invalid_access_limit") from None
    if any(not isinstance(e, Event) for e in events):
        raise ContractError("window_requires_normalized_events")
    for event in events:
        _check_access(event, limit)
    if len({(e.namespace, e.layer, e.source_system) for e in events}) > 1:
        raise ContractError("window_requires_one_namespace_layer_and_source")
    if len({e.event_id for e in events}) != len(events):
        raise ContractError("window_requires_unique_event_ids")
    events = tuple(sorted(events, key=lambda e: e.event_id))
    tier = max(
        (e.access_tier for e in events), key=tuple(AccessTier).index, default=limit
    )
    eligible = {actor: [] for actor in actors}
    omissions, incomplete = [], set()
    for e in events:
        if e.actor_id not in actors:
            reason = "undeclared_actor"
        elif e.time_quality.kind != TimeKind.EVENT:
            reason = (
                "missing_event_time"
                if e.event_time is None
                else e.time_quality.kind.value
            )
            incomplete.add(e.actor_id)
        elif not start <= e.event_time < stop:
            reason = "outside_interval"
        elif e.time_quality.precision_ms is None:
            reason = "unknown_precision"
            incomplete.add(e.actor_id)
        else:
            eligible[e.actor_id].append(e)
            continue
        omissions.append((e.event_id, reason))
    return events, tier, eligible, tuple(omissions), incomplete


def window_run(
    events: Iterable[Event],
    pairs: Iterable[tuple[str, str]],
    *,
    start: datetime,
    stop: datetime,
    period_seconds: int,
    windows_seconds: Iterable[float],
    coverage_complete: bool,
    regime_lengths=None,
    max_access: AccessTier = AccessTier.PUBLIC,
    max_null_work: int = 20_000_000,
) -> WindowRun:
    """Test all declared pairs × windows by exhaustive whole-period rotations.

    Supply a fully observed UTC interval [start, stop) covering at least two
    equal periods. The caller must justify invariance under rotating the later
    actor in lexical order. See docs/windows.md for assumptions and abstentions.
    """
    start, stop = utc_timestamp(start), utc_timestamp(stop)
    period = bounded_integer(period_seconds, "period_seconds", 10**11) * 1_000_000
    periods, remainder = divmod((stop - start) // _US, period)
    if remainder or not 2 <= periods <= 100_000:
        raise ContractError("expected_complete_repeated_periods")
    if type(coverage_complete) is not bool:
        raise ContractError("invalid_coverage_complete")
    maximum = bounded_integer(max_null_work, "max_null_work", 50_000_000)
    pairs, widths = _family(pairs, windows_seconds)
    family = len(pairs) * len(widths)
    actors = {actor for pair in pairs for actor in pair}
    events, tier, eligible, omissions, incomplete = _panel(
        events, actors, start, stop, max_access
    )
    if isinstance(regime_lengths, Set):
        raise ContractError("ordered_regimes_required")
    lengths = (
        (periods,)
        if regime_lengths is None
        else _bounded(regime_lengths, "regimes", 16)
    )
    if (
        any(type(k) is not int or k < 2 for k in lengths)
        or sum(lengths) != periods
        or prod(lengths) > 100_000
    ):
        raise ContractError("invalid_rotation_regimes")
    orbit_size = prod(lengths)
    visits = sum(len(eligible[a]) + len(eligible[b]) for a, b in pairs)
    overhead = len(pairs) * len(lengths) if len(lengths) > 1 else 0
    check_work((visits + overhead) * orbit_size * len(widths), maximum)
    times = {
        actor: sorted((e.event_time - start) // _US for e in rows)
        for actor, rows in eligible.items()
    }
    namespace = events[0].namespace if events else "local"
    created = max((e.observed_time for e in events), default=stop)
    snapshot = make_record("accepted_event_snapshot", {}, [], events, access_tier=tier)
    design = dict(
        start=start.isoformat(),
        stop=stop.isoformat(),
        period_seconds=period // 1_000_000,
        periods=periods,
        coverage_complete=coverage_complete,
        regime_lengths=lengths,
    )
    digest = content_hash([design, pairs, widths])
    context = SearchContext(
        discovery_or_confirmation="confirmation",
        windows_tested=tuple(w / 1_000_000 for w in widths),
        candidates_tested=family,
        features_tested=("CAP-WINDOW", "one_to_one_elapsed_time_matches"),
        correction="by",
    )
    pending = []
    for a, b in pairs:
        left, right = times[a], times[b]
        rows = eligible[a] + eligible[b]
        ids = tuple(sorted(e.event_id for e in rows))
        precision = max((e.time_quality.precision_ms for e in rows), default=0)
        candidate = stable_id("pair", {"namespace": namespace, "actors": [a, b]})
        for width in widths:
            if not coverage_complete:
                status = "incomplete_coverage"
            elif a in incomplete or b in incomplete:
                status = "incomplete_event_clocks"
            elif not left or not right:
                status = "insufficient_support"
            elif width < precision * 1000:
                status = "window_below_clock_precision"
            else:
                status = "tested"
            tested = status == "tested"
            estimate = effect = probability = None
            parameters = dict(
                **design,
                status=status,
                method="exact" if tested else "not_tested",
                actors=(a, b),
                event_counts=(len(left), len(right)),
                max_precision_ms=precision,
                window_us=width,
                design_hash=digest,
                experimental=False,
            )
            if tested:
                estimate, total, hits = (
                    _orbit(left, right, width, period, periods)
                    if len(lengths) == 1
                    else _stratified_orbit(left, right, width, period, lengths)
                )
                effect = (estimate * orbit_size - total) / orbit_size
                probability = hits / orbit_size
                parameters.update(
                    enumeration_size=orbit_size,
                    exceedances=hits,
                    expected_matches=total / orbit_size,
                )
            model = NullModel(
                (
                    "whole_period_rotation"
                    if len(lengths) == 1
                    else "within_regime_rotation"
                )
                if tested
                else "not_tested",
                parameters,
                (
                    "actor_counts",
                    "phase_within_period",
                    "cyclic_inter_event_gaps"
                    if len(lengths) == 1
                    else "within_regime_cyclic_gaps",
                ),
                (
                    "pairs_windows_and_schedule_prespecified",
                    "complete_uniform_exposure",
                    "conditional_invariance_under_rotation_of_actor_b",
                ),
            )
            pending.append(
                dict(
                    capability_id="CAP-TIME",
                    candidate_id=candidate,
                    claim_ceiling=ClaimCeiling.ALIGNMENT
                    if estimate
                    else ClaimCeiling.NONE,
                    support=Support(
                        events=len(ids), actors=int(bool(left)) + int(bool(right))
                    ),
                    event_ids=ids,
                    provenance_ids=(snapshot.provenance_id,),
                    namespace=namespace,
                    access_tier=tier,
                    software_version=__version__,
                    created_at=created,
                    estimate=estimate,
                    effect_size=effect,
                    p_value=probability,
                    null_model=model,
                    search_context=context,
                    warnings=("shared_exposure_not_controlled",)
                    if tested
                    else (status,),
                )
            )
    # Retain the entire family, including unavailable cells, without reporting
    # placeholder probabilities as if those cells had been tested.
    qvalues = by_fdr(
        [r["p_value"] if r["p_value"] is not None else 1.0 for r in pending]
    )
    results = []
    for data, q in zip(pending, qvalues):
        data["q_value"] = float(q) if data["p_value"] is not None else None
        results.append(EvidenceResult(result_id=stable_id("result", data), **data))
    return WindowRun(tuple(results), family, periods, tier, omissions, snapshot)
