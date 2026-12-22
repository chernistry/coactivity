"""Local review projections. No links, network clients or automatic actions."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import escape
from io import StringIO
from pathlib import Path
import unicodedata

import networkx as nx

from coactivity.interchange import _check_access, _private_output
from coactivity.provenance import canonical_json
from coactivity.schema import AccessTier, ContractError, Event, EvidenceResult

_EVENT_COLUMNS = (
    "namespace",
    "event_id",
    "actor_id",
    "event_type",
    "event_time",
    "observed_time",
    "imported_time",
    "layer",
    "episode_id",
    "object_id",
    "target_id",
    "provenance_id",
    "access_tier",
    "schema_version",
)


def _cell(value):
    if not isinstance(value, str):
        return value
    # Quote formulas even after whitespace, a BOM or compatibility normalization.
    probe = unicodedata.normalize("NFKC", value).replace("\ufeff", "")
    if probe.startswith(("\t", "\r", "\n")) or probe.lstrip().startswith(
        ("=", "+", "-", "@")
    ):
        return "'" + value
    return value


def event_csv(
    events: Iterable[Event], *, columns: Sequence[str], max_access=AccessTier.PUBLIC
) -> str:
    """Spreadsheet-oriented projection. Callers must choose permitted scalar fields."""
    columns = tuple(columns)
    if (
        not columns
        or any(column not in _EVENT_COLUMNS for column in columns)
        or len(set(columns)) != len(columns)
    ):
        raise ContractError("invalid_export_columns")
    stream = StringIO(newline="")
    writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
    writer.writerow(columns)
    for event in events:
        _check_access(event, max_access)
        row = event.to_dict()
        writer.writerow(_cell(row[name]) for name in columns)
    return stream.getvalue()


@dataclass(frozen=True)
class EvidenceEdge:
    """Explicit endpoints avoid guessing the meaning of a candidate identifier."""

    source: str
    target: str
    result: EvidenceResult

    def __post_init__(self):
        for label in (self.source, self.target):
            if (
                not isinstance(label, str)
                or not label.strip()
                or any(ord(c) < 32 for c in label)
            ):
                raise ContractError("invalid_edge_label")
        if not isinstance(self.result, EvidenceResult):
            raise ContractError("invalid_edge_evidence")


def _checked_edges(edges, max_access):
    namespace = None
    seen = set()
    for edge in edges:
        result = edge.result
        _check_access(result, max_access)
        if namespace is not None and result.namespace != namespace:
            raise ContractError("mixed_graph_namespaces")
        namespace = result.namespace
        if result.result_id in seen:
            raise ContractError("duplicate_edge_result")
        seen.add(result.result_id)
        yield edge


def evidence_graph(
    edges: Iterable[EvidenceEdge],
    *,
    directed: bool = False,
    max_access=AccessTier.PUBLIC,
) -> nx.MultiGraph:
    """One inferred edge per result. Nested fields use a canonical JSON string."""
    graph = nx.MultiDiGraph() if directed else nx.MultiGraph()
    for edge in _checked_edges(edges, max_access):
        result = edge.result
        graph.add_edge(
            edge.source,
            edge.target,
            key=result.result_id,
            result_id=result.result_id,
            edge_class="inferred",
            namespace=result.namespace,
            access_tier=result.access_tier.value,
            claim_ceiling=result.claim_ceiling.value,
            evidence_json=canonical_json(result),
        )
    return graph


def write_graph(
    edges: Iterable[EvidenceEdge],
    path,
    *,
    directed: bool = False,
    max_access=AccessTier.PUBLIC,
) -> None:
    """Write a GraphML or GEXF file. Parse XML only from trusted sources."""
    path = Path(path)
    writer = {".graphml": nx.write_graphml, ".gexf": nx.write_gexf}.get(path.suffix)
    if writer is None:
        raise ContractError("expected_graphml_or_gexf")
    graph = evidence_graph(edges, directed=directed, max_access=max_access)
    try:
        with _private_output(path) as stream:
            writer(graph, stream)
    except (OSError, ValueError, TypeError, nx.NetworkXError):
        raise ContractError("graph_write_failed") from None


_HEADER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Coactivity evidence</title>
<style>
body{max-width:62rem;margin:4vw auto;padding:0 1rem;font:1rem/1.5 system-ui;color:#163448}
details{border-top:1px solid #b6c9d2;padding:1rem 0}summary{cursor:pointer;color:#065c69;font-weight:600}
pre,summary,td{overflow-wrap:anywhere;white-space:pre-wrap}table{width:100%;table-layout:fixed}
td,th{text-align:left;vertical-align:top;border-bottom:1px solid #deeaef;padding:.4rem}
th{font-size:.85rem}pre{padding:1rem;background:#f1f6f8}details details{margin-top:1rem}
</style></head><body><h1>Coactivity evidence</h1>
<p>Edges are inferred associations. Expand an edge to review the cited observations
and the assumptions behind the estimate.</p>"""


def offline_html(
    edges: Iterable[EvidenceEdge],
    events: Iterable[Event],
    *,
    max_access=AccessTier.PUBLIC,
) -> str:
    """Review a closed set of evidence links using native HTML disclosure controls."""
    index = {}
    for event in events:
        _check_access(event, max_access)
        key = event.namespace, event.event_id
        if key in index:
            raise ContractError("duplicate_report_event")
        index[key] = event
    parts = [_HEADER]
    for edge in _checked_edges(edges, max_access):
        result = edge.result
        parts.append(
            f"<details><summary>{escape(edge.source)} · {escape(edge.target)}"
            f" · {escape(result.capability_id)} · {escape(result.result_id)}</summary>"
            f"<p>Claim ceiling <b>{escape(result.claim_ceiling.value)}</b> · "
            f"Support {result.support.episodes} episodes, {result.support.events} events</p>"
            f"<p>Reference model {escape(result.null_model.id)} · "
            f"Estimate {result.estimate if result.estimate is not None else 'unavailable'} · "
            f"p {result.p_value if result.p_value is not None else 'untested'} · "
            f"q {result.q_value if result.q_value is not None else 'unadjusted'}</p>"
            "<table><thead><tr><th>Event</th><th>Actor</th><th>Type</th>"
            "<th>Occurrence (UTC)</th><th>Time quality</th><th>Provenance</th></tr></thead><tbody>"
        )
        for event_id in result.event_ids:
            event = index.get((result.namespace, event_id))
            if event is None:
                raise ContractError("missing_report_event")
            _check_access(event, result.access_tier)
            cells = (
                event.event_id,
                event.actor_id,
                event.event_type,
                event.to_dict()["event_time"] or "Unknown",
                event.time_quality.kind.value,
                event.provenance_id,
            )
            parts.append(
                "<tr>" + "".join(f"<td>{escape(s)}</td>" for s in cells) + "</tr>"
            )
        parts.append(
            "</tbody></table><details><summary>Full evidence record</summary>"
            f"<pre>{escape(canonical_json(result))}</pre></details></details>"
        )
    return "".join(parts) + "</body></html>"
