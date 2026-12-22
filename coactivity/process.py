"""Local object traces. Explicit parentage is separate from time-based grouping."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime, timedelta, timezone
import json

import networkx as nx

from coactivity.ingest import InputLimitError, _unique_object
from coactivity.interchange import _check_access
from coactivity.provenance import canonical_json
from coactivity.schema import (
    AccessTier,
    ContractError,
    Event,
    ObjectRelation,
    Record,
    TimeKind,
)

PROCESS_VERSION = "coactivity.process/v1"


@dataclass(frozen=True)
class ObjectEpisode(Record):
    namespace: str
    object_type: str
    object_id: str
    event_ids: tuple[str, ...]
    source_systems: tuple[str, ...]
    provenance_ids: tuple[str, ...]
    access_tier: AccessTier
    max_gap_seconds: int
    edge_class: str = "inferred"


@dataclass(frozen=True)
class ProcessLog:
    """A closed, single-scope snapshot. No record implies a real-world action."""

    events: tuple[Event, ...]
    relations: tuple[ObjectRelation, ...] = ()

    def __post_init__(self):
        for name, kind, key in (
            ("events", Event, "event_id"),
            ("relations", ObjectRelation, "relation_id"),
        ):
            try:
                records = tuple(getattr(self, name))
            except TypeError:
                raise ContractError("invalid_process_collection") from None
            if any(not isinstance(item, kind) for item in records):
                raise ContractError("invalid_process_record")
            index = {getattr(item, key): item for item in records}
            if len(index) != len(records):
                raise ContractError("duplicate_process_identifier")
            object.__setattr__(self, name, tuple(index[k] for k in sorted(index)))
        scopes = {
            (row.namespace, row.access_tier) for row in (*self.events, *self.relations)
        }
        if len(scopes) > 1:
            raise ContractError("mixed_process_scope")
        ids = {e.event_id for e in self.events}
        if any(pid not in ids for e in self.events for pid in e.parent_event_ids):
            raise ContractError("missing_parent_event")
        for r in self.relations:
            for kind, key in ((r.left_type, r.left_id), (r.right_type, r.right_id)):
                if kind == "event" and key not in ids:
                    raise ContractError("missing_relation_event")
            if r.relation_type == "parent" and (r.left_type, r.right_type) != (
                "event",
                "event",
            ):
                raise ContractError("invalid_parent_endpoints")
        if not nx.is_directed_acyclic_graph(self.parent_graph()):
            raise ContractError("parent_cycle")

    def _projection(self):
        if not (self.events or self.relations):
            return nx.MultiDiGraph()
        row = (self.events or self.relations)[0]
        return nx.MultiDiGraph(
            namespace=row.namespace, access_tier=row.access_tier.value
        )

    def parent_graph(self) -> nx.MultiDiGraph:
        """Explicit parents only, directed from parent event to child event."""
        graph = self._projection()
        for event in self.events:
            graph.add_node(
                event.event_id,
                source_system=event.source_system,
                provenance_id=event.provenance_id,
            )
            for key in event.parent_event_ids:
                graph.add_edge(
                    key,
                    event.event_id,
                    edge_class="observed",
                    source="parent_event_ids",
                    provenance_id=event.provenance_id,
                )
        for relation in self.relations:
            if relation.relation_type == "parent":
                graph.add_edge(
                    relation.left_id,
                    relation.right_id,
                    edge_class="observed",
                    source="relation",
                    relation_id=relation.relation_id,
                    provenance_id=relation.provenance_id,
                )
        return graph

    def observed_graph(self) -> nx.MultiDiGraph:
        """Typed nodes avoid collisions between event, object and domain-specific IDs."""
        graph = self._projection()
        for event in self.events:
            node = ("event", event.event_id)
            graph.add_node(
                node,
                event_type=event.event_type,
                source_system=event.source_system,
                provenance_id=event.provenance_id,
                access_tier=event.access_tier.value,
                namespace=event.namespace,
            )
            for parent in event.parent_event_ids:
                graph.add_edge(
                    ("event", parent),
                    node,
                    relation_type="parent",
                    edge_class="observed",
                    provenance_id=event.provenance_id,
                )
            for obj in event.objects:
                graph.add_edge(
                    node,
                    ("object", obj),
                    relation_type="involves",
                    edge_class="observed",
                    provenance_id=event.provenance_id,
                )
        for r in self.relations:
            graph.add_edge(
                (r.left_type, r.left_id),
                (r.right_type, r.right_id),
                edge_class="observed",
                **r.to_dict(),
            )
        return graph

    def replay(self) -> tuple[Event, ...]:
        """Parent-first display order. Event ID breaks ties without inferring links."""
        rows = {e.event_id: e for e in self.events}

        def order(key):
            e = rows[key]
            return (
                e.event_time
                if e.usable_event_time
                else datetime.max.replace(tzinfo=timezone.utc),
                key,
            )

        keys = nx.lexicographical_topological_sort(self.parent_graph(), key=order)
        return tuple(rows[key] for key in keys)

    def cascade(self, root_id: str) -> tuple[Event, ...]:
        graph = self.parent_graph()
        if root_id not in graph:
            raise ContractError("unknown_cascade_root")
        reachable = nx.descendants(graph, root_id) | {root_id}
        return tuple(e for e in self.replay() if e.event_id in reachable)

    def object_trace(
        self, object_id: str, *, object_type="object"
    ) -> tuple[Event, ...]:
        """Membership comes from Event.objects and explicit event → object involves rows."""
        by_id = {e.event_id: e for e in self.events}
        members = {
            e.event_id
            for e in self.events
            if object_type == "object" and object_id in e.objects
        }
        for r in self.relations:
            if (r.left_type, r.relation_type, r.right_type, r.right_id) != (
                "event",
                "involves",
                object_type,
                object_id,
            ):
                continue
            event = by_id[r.left_id]
            if r.valid_from or r.valid_to:
                if not event.usable_event_time:
                    continue
                if r.valid_from and event.event_time < r.valid_from:
                    continue
                if r.valid_to and event.event_time >= r.valid_to:
                    continue
            members.add(r.left_id)
        return tuple(e for e in self.replay() if e.event_id in members)

    def infer_episodes(
        self, object_id: str, *, max_gap_seconds: int, object_type="object"
    ) -> tuple[ObjectEpisode, ...]:
        """Partition observed event clocks by adjacent gaps without changing parentage."""
        if type(max_gap_seconds) is not int or max_gap_seconds < 0:
            raise ContractError("invalid_episode_gap")
        trace = self.object_trace(object_id, object_type=object_type)
        timed = sorted(
            (e for e in trace if e.time_quality.kind == TimeKind.EVENT),
            key=lambda e: (e.event_time, e.event_id),
        )
        groups = []
        for e in timed:
            if (
                not groups
                or (e.event_time - groups[-1][-1].event_time)
                // timedelta(microseconds=1)
                > max_gap_seconds * 1_000_000
            ):
                groups.append([])
            groups[-1].append(e)
        return tuple(
            ObjectEpisode(
                group[0].namespace,
                object_type,
                object_id,
                tuple(e.event_id for e in group),
                tuple(e.source_system for e in group),
                tuple(e.provenance_id for e in group),
                group[0].access_tier,
                max_gap_seconds,
            )
            for group in groups
        )

    def to_json(self, *, max_access=AccessTier.PUBLIC) -> str:
        """Full-fidelity snapshot in the package's own versioned JSON format."""
        for item in (*self.events, *self.relations):
            _check_access(item, max_access)
        return canonical_json(
            {
                "schema_version": PROCESS_VERSION,
                "events": self.events,
                "relations": self.relations,
            }
        )

    @classmethod
    def from_json(
        cls, raw: str, *, max_access=AccessTier.PUBLIC, max_bytes=64 * 1024 * 1024
    ) -> ProcessLog:
        if not isinstance(raw, str) or type(max_bytes) is not int or max_bytes < 1:
            raise ContractError("invalid_process_input")
        try:
            if len(raw) > max_bytes or len(raw.encode("utf-8")) > max_bytes:
                raise InputLimitError("input_byte_limit_exceeded")
            envelope = json.loads(raw, object_pairs_hook=_unique_object)
            if (
                not isinstance(envelope, dict)
                or set(envelope) != {"schema_version", "events", "relations"}
                or envelope["schema_version"] != PROCESS_VERSION
            ):
                raise ContractError("unsupported_process_schema")
            for name, kind in (("events", Event), ("relations", ObjectRelation)):
                expected = {f.name for f in fields(kind)}
                if not isinstance(envelope[name], list) or any(
                    not isinstance(row, dict) or set(row) != expected
                    for row in envelope[name]
                ):
                    raise ContractError("invalid_process_fields")
            events = tuple(Event.from_dict(row) for row in envelope["events"])
            relations = tuple(ObjectRelation(**row) for row in envelope["relations"])
            for item in (*events, *relations):
                _check_access(item, max_access)
            return cls(events, relations)
        except ContractError:
            raise
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise ContractError("invalid_process_json") from None
