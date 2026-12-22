from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json

import networkx as nx
import pytest

from coactivity.process import ProcessLog
from coactivity.schema import (
    AccessTier,
    ContractError,
    Event,
    ObjectRelation,
    TimeQuality,
)


def sample(key, sec, *, parents=(), objects=()):
    time = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=sec)
    return Event(
        key,
        "unit",
        time,
        time,
        "sample",
        object_ids=objects,
        parent_event_ids=parents,
        time_quality=TimeQuality("event", 1),
        source_system="sensor-" + key,
        provenance_id="p-" + key,
    )


def link(key, left, kind, right):
    return ObjectRelation(key, "event", left, kind, "event", right, "prov-" + key)


def ids(events):
    return tuple(e.event_id for e in events)


def test_fan_out_fan_in_and_typed_cycles_stay_separate():
    rows = (
        sample("start", 0, objects=("A", "B")),
        sample("retry", 1, parents=("start",), objects=("A",)),
        sample("repeat", 2, parents=("start",), objects=("B",)),
        sample("done", 3, parents=("retry", "repeat")),
    )
    links = (
        link("r1", "retry", "retry_of", "start"),
        link("r2", "start", "reversal", "retry"),
    )
    log = ProcessLog(tuple(reversed(rows)), links)
    assert ids(log.replay()) == ("start", "retry", "repeat", "done")
    assert ids(log.cascade("retry")) == ("retry", "done")
    assert (
        log.parent_graph().in_degree("done") == 2
        and log.parent_graph().out_degree("start") == 2
    )
    assert nx.is_directed_acyclic_graph(log.parent_graph())
    observed = log.observed_graph()
    assert not nx.is_directed_acyclic_graph(observed)
    assert {d["relation_type"] for _, _, d in observed.edges(data=True)} == {
        "involves",
        "parent",
        "retry_of",
        "reversal",
    }
    assert all(d["edge_class"] == "observed" for _, _, d in observed.edges(data=True))
    assert ids(log.object_trace("A")) == ("start", "retry")
    assert ids(log.object_trace("B")) == ("start", "repeat")
    assert ProcessLog.from_json(log.to_json()) == log


def test_typed_memberships_respect_half_open_validity_and_event_clock():
    first, second = sample("a", 0), sample("b", 1)
    membership = ObjectRelation(
        "r1",
        "event",
        "a",
        "involves",
        "lot",
        "L",
        "p",
        valid_from=first.event_time,
        valid_to=second.event_time,
    )
    log = ProcessLog(
        (first, second),
        (membership, replace(membership, relation_id="r2", left_id="b")),
    )
    assert ids(log.object_trace("L", object_type="lot")) == ("a",)
    assert not log.object_trace("L")


def test_grouping_never_invents_a_parent_or_uses_batch_times():
    rows = [sample(k, sec, objects=("A",)) for k, sec in (("a", 0), ("b", 3), ("c", 7))]
    rows.append(
        replace(sample("x", 5, objects=("A",)), time_quality=TimeQuality("batch"))
    )
    log = ProcessLog(tuple(rows))
    groups = log.infer_episodes("A", max_gap_seconds=3)
    assert [g.event_ids for g in groups] == [("a", "b"), ("c",)]
    assert groups[0].source_systems == ("sensor-a", "sensor-b")
    assert groups[0].provenance_ids == ("p-a", "p-b")
    assert all(g.edge_class == "inferred" for g in groups)
    assert log.parent_graph().number_of_edges() == 0
    assert ids(log.cascade("a")) == ("a",)


def test_parent_links_are_closed_and_acyclic_even_across_carriers():
    child, parent = sample("c", 1, parents=("p",)), sample("p", 2)
    assert ids(ProcessLog((child, parent)).replay()) == ("p", "c")
    with pytest.raises(ContractError, match="parent_cycle"):
        ProcessLog((child, parent), (link("cycle", "c", "parent", "p"),))
    with pytest.raises(ContractError, match="missing_parent"):
        ProcessLog((child,))
    with pytest.raises(ContractError, match="missing_relation"):
        ProcessLog((parent,), (link("x", "p", "retry", "unknown"),))
    with pytest.raises(ContractError, match="duplicate_process"):
        ProcessLog((parent, parent))


def test_process_transport_rejects_tier_downgrade_and_ambiguous_input():
    high = AccessTier.AUTHORIZED_FIRST_PARTY
    x = replace(sample("a", 0), access_tier=high, namespace="first_party")
    r = replace(
        link("relation", "a", "retry", "a"), access_tier=high, namespace="first_party"
    )
    log = ProcessLog((x,), (r,))
    assert log.observed_graph().graph["access_tier"] == high.value
    assert log.parent_graph().graph["namespace"] == "first_party"
    with pytest.raises(ContractError, match="access_denied"):
        log.to_json()
    raw = log.to_json(max_access=high)
    with pytest.raises(ContractError, match="access_denied"):
        ProcessLog.from_json(raw)
    assert ProcessLog.from_json(raw, max_access=high) == log
    altered = json.loads(raw)
    del altered["relations"][0]["access_tier"]
    with pytest.raises(ContractError, match="invalid_process_fields"):
        ProcessLog.from_json(json.dumps(altered), max_access=high)
    with pytest.raises(ContractError, match="input_byte_limit"):
        ProcessLog.from_json(raw, max_bytes=1)
    with pytest.raises(ContractError, match="duplicate_json_key"):
        ProcessLog.from_json('{"x":1,"x":2}')
