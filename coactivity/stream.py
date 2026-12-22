"""Bounded, incremental episode order and exact-object window evidence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from types import MappingProxyType

from coactivity._incremental import EventIndex
from coactivity.core.stats_utils import validate_integer
from coactivity.ingest import IngestResult, InputLimitError
from coactivity.interchange import _check_access
from coactivity.pipeline import _assemble_bundle
from coactivity.provenance import content_hash
from coactivity.schema import AccessTier, ContractError, Event, Record, utc_timestamp


@dataclass(frozen=True)
class Revision(Record):
    number: int
    event_id: str
    old_hash: str | None
    new_hash: str
    reason: str
    late: bool
    namespace: str
    access_tier: AccessTier


@dataclass(frozen=True)
class Progress(Record):
    state: str
    revision: int
    watermark: datetime | None
    events: int
    late_revisions: int
    unusable_times: int
    object_links: int
    candidate_comparisons: int
    order_comparisons: int
    candidate_pairs: int
    order_pairs: int
    last_work: int
    last_candidate_pairs: int
    last_order_pairs: int
    namespace: str
    access_tier: AccessTier


@dataclass(frozen=True)
class PairSupport(Record):
    state: str
    revision: int
    actor_a: str
    actor_b: str
    a_first: int
    b_first: int
    ties: int
    object_matches: int
    namespace: str
    access_tier: AccessTier

    @property
    def support(self):
        return self.a_first + self.b_first


def _parameters(options):
    result = dict(window_seconds=300, min_support=2, seed=7, max_comparisons=500_000)
    if set(options) - result.keys():
        raise ContractError("invalid_ledger_analysis_parameters")
    result.update(options)
    window = result["window_seconds"]
    try:
        if type(window) not in (int, float) or not math.isfinite(window) or window < 0:
            raise ContractError("invalid_window_seconds")
    except OverflowError:
        raise ContractError("invalid_window_seconds") from None
    result["window_seconds"] = float(window)
    try:
        result["min_support"] = validate_integer(
            result["min_support"], "min_support", minimum=1
        )
    except (TypeError, ValueError):
        raise ContractError("invalid_min_support") from None
    if type(result["seed"]) is not int or result["seed"] < 0:
        raise ContractError("invalid_seed")
    if type(result["max_comparisons"]) is not int or result["max_comparisons"] < 1:
        raise ContractError("invalid_candidate_limits")
    return result


class EventLedger:
    """Bounded in-memory log. Sealing prevents later updates to this ledger.

    A watermark is a declared operational completeness boundary, not a
    statistical stopping rule. Single-writer updates retract the old occurrence
    before adding its replacement. Use progress and pair_support between snapshots.
    """

    def __init__(
        self,
        *,
        max_events=100_000,
        max_revisions=1_000_000,
        max_object_links=500_000,
        max_update_work=1_000_000,
        **analysis_parameters,
    ):
        if type(max_events) is not int or max_events < 1:
            raise ContractError("invalid_ledger_limit")
        if type(max_revisions) is not int or max_revisions < 1:
            raise ContractError("invalid_revision_limit")
        if any(
            type(n) is not int or n < 1 for n in (max_object_links, max_update_work)
        ):
            raise ContractError("invalid_ledger_index_limit")
        self._parameters = _parameters(analysis_parameters)
        self._index = EventIndex(self._parameters, max_object_links, max_update_work)
        self._late = 0
        self._events = {}
        self._revisions = []
        self._watermark = None
        self._sealed = False
        self._scope = None
        self.max_events = max_events
        self.max_revisions = max_revisions
        self.analysis_parameters = MappingProxyType(dict(analysis_parameters))

    @property
    def revisions(self):
        return tuple(self._revisions)

    @property
    def watermark(self):
        return self._watermark

    @property
    def state(self):
        return "final" if self._sealed else "provisional"

    def advance_watermark(self, instant):
        if self._sealed:
            raise ContractError("ledger_is_sealed")
        instant = utc_timestamp(instant)
        if self._watermark is not None and instant < self._watermark:
            raise ContractError("watermark_cannot_move_backwards")
        self._watermark = instant

    def add(self, event: Event):
        return self._put(event, reason="new_event", allow_revision=False)

    def revise(self, event: Event, *, reason: str):
        if not isinstance(reason, str) or not reason.strip():
            raise ContractError("revision_reason_required")
        if not isinstance(event, Event):
            raise ContractError("ledger_requires_normalized_event")
        if event.event_id not in self._events:
            raise ContractError("revision_requires_existing_event")
        return self._put(event, reason=reason, allow_revision=True)

    def _put(self, event, *, reason, allow_revision):
        if self._sealed:
            raise ContractError("ledger_is_sealed")
        if not isinstance(event, Event):
            raise ContractError("ledger_requires_normalized_event")
        scope = (event.namespace, event.layer, event.source_system)
        if self._scope is not None and scope != self._scope:
            raise ContractError("ledger_requires_one_scope")
        old = self._events.get(event.event_id)
        if (
            old is not None
            and old == event
            and content_hash(old) == content_hash(event)
        ):
            return False
        if old is not None and not allow_revision:
            raise ContractError("conflicting_event_requires_revision")
        if old is not None and list(AccessTier).index(event.access_tier) < list(
            AccessTier
        ).index(old.access_tier):
            raise ContractError("revision_cannot_downgrade_access")
        if len(self._revisions) >= self.max_revisions:
            raise InputLimitError("ledger_revision_limit_exceeded")
        if old is None and len(self._events) >= self.max_events:
            raise InputLimitError("ledger_event_limit_exceeded")
        late = self._watermark is not None and any(
            version is not None
            and version.event_time is not None
            and version.event_time <= self._watermark
            for version in (old, event)
        )
        # Hash both versions before committing any part of the update.
        revision = Revision(
            len(self._revisions) + 1,
            event.event_id,
            None if old is None else content_hash(old),
            content_hash(event),
            reason,
            late,
            event.namespace,
            event.access_tier,
        )
        self._index.update(old, event)
        self._late += int(late)
        self._events[event.event_id] = event
        self._scope = scope
        self._revisions.append(revision)
        return True

    def progress(self, *, max_access=AccessTier.PUBLIC):
        """Constant-size diagnostics, without building a result family or export."""
        index = self._index
        _check_access(index, max_access)
        return Progress(
            self.state,
            len(self._revisions),
            self.watermark,
            len(self._events),
            self._late,
            index.flags["excluded"],
            index.links,
            index.comparisons,
            index.order_comparisons,
            len(index.matches),
            len(index.signs),
            index.last_work,
            index.last_candidate_pairs,
            index.last_order_pairs,
            index.namespace,
            index.access_tier,
        )

    def pair_support(self, actor_a, actor_b, *, max_access=AccessTier.PUBLIC):
        """Raw counts in caller order. Zero matches need not imply inactivity."""
        index = self._index
        _check_access(index, max_access)
        if (
            not all(
                isinstance(a, str) and a in index.actors for a in (actor_a, actor_b)
            )
            or actor_a == actor_b
        ):
            raise ContractError("expected_two_distinct_ledger_actors")
        key = tuple(sorted((actor_a, actor_b)))
        counts = index.counts.get(key, {})
        a, b = counts.get("a_first", 0), counts.get("b_first", 0)
        if actor_a > actor_b:
            a, b = b, a
        return PairSupport(
            self.state,
            len(self._revisions),
            actor_a,
            actor_b,
            a,
            b,
            counts.get("tie", 0),
            len(index.matches.get(key, ())),
            index.namespace,
            index.access_tier,
        )

    def snapshot(self):
        """Render the current complete family, including global rarity and BY."""
        last = datetime.max.replace(tzinfo=timezone.utc)
        events = tuple(
            sorted(
                self._events.values(), key=lambda e: (e.event_time or last, e.event_id)
            )
        )
        n = len(events)
        return _assemble_bundle(
            IngestResult(events, (), (), (), n),
            self._index.candidates(n),
            self._index.order(n),
            self._parameters,
        )

    def seal(self):
        if self._watermark is None or any(
            not event.usable_event_time or event.event_time > self._watermark
            for event in self._events.values()
        ):
            raise ContractError("sealing_requires_complete_event_time_boundary")
        self._sealed = True
