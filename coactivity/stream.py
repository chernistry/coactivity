"""Reference watermark/revision infrastructure using exact batch recomputation."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from coactivity.ingest import IngestResult, InputLimitError
from coactivity.pipeline import analyze_events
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


class EventLedger:
    """Bounded in-memory log. Sealing prevents later updates to this ledger.

    A watermark is a declared operational completeness boundary, not a
    statistical stopping rule. Repeated snapshots do not control optional
    stopping. Results are rebuilt so late evidence cannot silently go stale.
    """
    def __init__(self, *, max_events=100_000, max_revisions=1_000_000, **analysis_parameters):
        if type(max_events) is not int or max_events < 1:
            raise ContractError("invalid_ledger_limit")
        if type(max_revisions) is not int or max_revisions < 1:
            raise ContractError("invalid_revision_limit")
        if set(analysis_parameters)-{"window_seconds", "min_support", "seed", "max_comparisons"}:
            raise ContractError("invalid_ledger_analysis_parameters")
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
        if old == event:
            return False
        if old is not None and not allow_revision:
            raise ContractError("conflicting_event_requires_revision")
        if old is not None and list(AccessTier).index(event.access_tier) < list(AccessTier).index(old.access_tier):
            raise ContractError("revision_cannot_downgrade_access")
        if len(self._revisions) >= self.max_revisions:
            raise InputLimitError("ledger_revision_limit_exceeded")
        if old is None and len(self._events) >= self.max_events:
            raise InputLimitError("ledger_event_limit_exceeded")
        late = self._watermark is not None and any(
            version is not None and version.event_time is not None and version.event_time <= self._watermark
            for version in (old, event)
        )
        # Hash both versions before committing any part of the update.
        revision = Revision(len(self._revisions) + 1, event.event_id,
            None if old is None else content_hash(old), content_hash(event), reason, late,
            event.namespace, event.access_tier)
        self._events[event.event_id] = event
        self._scope = scope
        self._revisions.append(revision)
        return True

    def snapshot(self):
        events = tuple(self._events.values())
        return analyze_events(IngestResult(events, (), (), (), len(events)), max_rows=self.max_events, **self.analysis_parameters)

    def seal(self):
        if self._watermark is None or any(not event.usable_event_time or event.event_time > self._watermark for event in self._events.values()):
            raise ContractError("sealing_requires_complete_event_time_boundary")
        self._sealed = True
