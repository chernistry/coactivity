"""Bound pair presence and first order under partial observation on a UTC grid."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from coactivity.provenance import ProvenanceRecord, make_record
from coactivity.schema import AccessTier, ContractError, Record, _label, utc_timestamp

_TICK = timedelta(microseconds=1)
Span = tuple[datetime, datetime]


@dataclass(frozen=True)
class Channel(Record):
    status: str
    observed_events: int
    covered_us: int
    gaps: tuple[Span, ...]
    first_possible: Optional[datetime]
    first_latest: Optional[datetime]


@dataclass(frozen=True)
class CoverageEpisode(Record):
    episode_id: str
    window: Span
    a: Channel
    b: Channel
    joint_covered_us: int
    presence: str
    order: str


@dataclass(frozen=True)
class CoverageRun(Record):
    actors: tuple[str, str]
    episodes: tuple[CoverageEpisode, ...]
    lower: int
    upper: int
    snapshot: ProvenanceRecord
    access_tier: AccessTier
    namespace: str
    claim: str = "descriptive_episode_bounds"


def _fields(row, keys):
    if not isinstance(row, dict) or set(row) != set(keys):
        raise ContractError("invalid_coverage_fields")


def _span(raw):
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise ContractError("invalid_interval")
    start, stop = map(utc_timestamp, raw)
    if start >= stop:
        raise ContractError("empty_or_reversed_interval")
    return start, stop


def _spans(raw, window, remaining):
    if not isinstance(raw, (tuple, list)):
        raise ContractError("invalid_intervals")
    remaining[0] -= len(raw)
    if remaining[0] < 0:
        raise ContractError("coverage_interval_limit")
    spans = tuple(sorted(_span(item) for item in raw))
    if any(a < window[0] or b > window[1] for a, b in spans):
        raise ContractError("interval_outside_window")
    return spans


def _gaps(coverage, window):
    cursor, end = window
    for start, stop in coverage:
        if start > cursor:
            yield cursor, start
        cursor = max(cursor, stop)
    if cursor < end:
        yield cursor, end


def _duration(spans):
    return sum((b - a) // _TICK for a, b in spans)


def _channel(row, window, remaining):
    _fields(row, ("covered", "events"))
    covered = _spans(row["covered"], window, remaining)
    events = _spans(row["events"], window, remaining)
    gaps = tuple(_gaps(covered, window))
    duration = _duration((window,)) - _duration(gaps)
    # Each positive is independently documented, including outside complete
    # monitoring. A blind interval may hide an even earlier occurrence.
    if events:
        first = min(events[0][0], gaps[0][0]) if gaps else events[0][0]
        latest = min(end for _, end in events) - _TICK
        result = Channel("seen", len(events), duration, gaps, first, latest)
    else:
        result = Channel("unknown" if gaps else "absent", 0, duration, gaps, None, None)
    return result, (covered, events)


def _decision(a, b):
    if "absent" in (a.status, b.status):
        return "excluded", "not_applicable"
    if "unknown" in (a.status, b.status):
        return "possible", "unresolved"
    if a.first_latest < b.first_possible:
        return "confirmed", "a_first"
    if b.first_latest < a.first_possible:
        return "confirmed", "b_first"
    return "confirmed", "unresolved"


def coverage_run(episodes, *, actors, namespace="local", access_tier="public"):
    """Audit one fixed pair across declared windows. All spans are [start, stop).

    A covered interval promises complete recording for its channel. Each event
    interval contains one occurrence with an unknown microsecond timestamp.
    Independent positive evidence may be supplied even during a recording gap.
    No independence between windows is presumed.
    """
    if not isinstance(actors, (tuple, list)) or len(actors) != 2:
        raise ContractError("invalid_coverage_pair")
    actors = tuple(_label(a, "actor_id") for a in actors)
    if actors[0] == actors[1]:
        raise ContractError("invalid_coverage_pair")
    namespace = _label(namespace, "namespace")
    try:
        tier = AccessTier(access_tier)
    except (ValueError, TypeError):
        raise ContractError("invalid_access_tier") from None
    if namespace == "first_party" and tier != AccessTier.AUTHORIZED_FIRST_PARTY:
        raise ContractError("first_party_namespace_requires_authorized_access")
    if not isinstance(episodes, (list, tuple)) or not 1 <= len(episodes) <= 10_000:
        raise ContractError("invalid_coverage_roster")
    remaining = [100_000]
    inputs, results = {}, {}
    for row in episodes:
        _fields(row, ("episode_id", "window", "a", "b"))
        name = _label(row["episode_id"], "episode_id")
        if name in results:
            raise ContractError("duplicate_coverage_episode")
        window = _span(row["window"])
        a, left = _channel(row["a"], window, remaining)
        b, right = _channel(row["b"], window, remaining)
        # The complement of the union of the gaps is joint coverage.
        joint = _duration(_gaps(sorted(a.gaps + b.gaps), window))
        inputs[name] = (window, left, right)
        results[name] = CoverageEpisode(name, window, a, b, joint, *_decision(a, b))
    ordered = tuple(results[name] for name in sorted(results))
    lower = sum(e.presence == "confirmed" for e in ordered)
    upper = len(ordered) - sum(e.presence == "excluded" for e in ordered)
    params = dict(
        actors=actors,
        namespace=namespace,
        grid="utc_microsecond_half_open",
        coverage="complete_within_declared_spans",
        access_tier=tier,
    )
    receipt = make_record(
        "pair_coverage", params, [inputs], (ordered, lower, upper), access_tier=tier
    )
    return CoverageRun(actors, ordered, lower, upper, receipt, tier, namespace)
