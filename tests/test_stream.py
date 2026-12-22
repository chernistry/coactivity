from dataclasses import replace
import random

import pytest

from coactivity import analyze_events
from coactivity.cli import demo_rows
from coactivity.ingest import InputLimitError, normalize_events
from coactivity.schema import ContractError
from coactivity.stream import EventLedger


def test_random_delays_equal_batch_and_duplicate_ingest():
    events = list(normalize_events(demo_rows()).events)
    random.Random(5).shuffle(events)
    ledger = EventLedger()
    ledger.advance_watermark("2031-02-02T23:00:00Z")
    for event in events:
        assert ledger.add(event)
        assert not ledger.add(event)
    assert ledger.snapshot().manifest() == analyze_events(demo_rows()).manifest()
    assert len(ledger.revisions) == 6 and sum(revision.late for revision in ledger.revisions) == 4
    assert ledger.state == "provisional"


def test_revision_changes_conclusion_and_seal_stops_updates():
    events = list(normalize_events(demo_rows()).events)
    ledger = EventLedger()
    for event in events:
        ledger.add(event)
    changed = replace(events[-1], event_time="2031-02-03T09:59:00Z")
    with pytest.raises(ContractError):
        ledger.add(changed)
    ledger.revise(changed, reason="corrected occurrence clock")
    order = next(result for result in ledger.snapshot().results if result.capability_id == "CAP-ORDER")
    assert order.p_value == 1 and order.estimate == pytest.approx(2/3)
    assert ledger.revisions[-1].old_hash != ledger.revisions[-1].new_hash
    ledger.advance_watermark("2031-02-04T00:00:00Z")
    ledger.seal()
    assert ledger.state == "final"
    with pytest.raises(ContractError):
        ledger.add(events[0])


def test_bounds_access_and_missing_time():
    event = normalize_events(demo_rows()).events[0]
    ledger = EventLedger(max_revisions=1)
    ledger.add(event)
    with pytest.raises(InputLimitError):
        ledger.revise(replace(event, event_time="2031-02-01T09:00:00Z"), reason="new clock")
    with pytest.raises(ContractError):
        ledger.revise({}, reason="invalid")
    with pytest.raises(ContractError):
        EventLedger(max_rows=2)
    private = replace(event, access_tier="authorized_first_party")
    ledger = EventLedger()
    ledger.add(private)
    with pytest.raises(ContractError, match="downgrade"):
        ledger.revise(event, reason="attempted public copy")
    ledger = EventLedger()
    ledger.add(replace(event, event_time=None, time_quality={"kind": "unknown"}))
    ledger.advance_watermark("2031-02-04T00:00:00Z")
    with pytest.raises(ContractError):
        ledger.seal()


def test_hash_failure_does_not_change_events_scope_or_history(monkeypatch):
    from coactivity import stream
    event = normalize_events(demo_rows()).events[0]
    ledger = EventLedger()
    def fail(_):
        raise ValueError("hash_failure")
    with monkeypatch.context() as patch:
        patch.setattr(stream, "content_hash", fail)
        with pytest.raises(ValueError, match="hash_failure"):
            ledger.add(event)
    assert not ledger.revisions and not ledger.snapshot().ingestion.events
    protected = replace(event, namespace="restricted", access_tier="authorized_first_party")
    assert ledger.add(protected)
    rev, = ledger.revisions
    assert rev.namespace == protected.namespace and rev.access_tier == protected.access_tier
    with monkeypatch.context() as patch:
        patch.setattr(stream, "content_hash", fail)
        with pytest.raises(ValueError, match="hash_failure"):
            ledger.revise(replace(protected, actor_id="new"), reason="correction")
    assert ledger.revisions == (rev,)
    assert ledger.snapshot().ingestion.events == (protected,)


def test_correction_removing_a_past_event_is_late():
    event = normalize_events(demo_rows()).events[0]
    ledger = EventLedger()
    ledger.add(event)
    ledger.advance_watermark(event.event_time)
    ledger.revise(replace(event, event_time="2031-02-04T12:00:00Z"), reason="changed day")
    assert ledger.revisions[-1].late
