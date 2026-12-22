from __future__ import annotations

import csv
from dataclasses import replace
from io import StringIO
import json

import networkx as nx
import pytest

from coactivity.exports import (
    EvidenceEdge,
    event_csv,
    evidence_graph,
    offline_html,
    write_graph,
)
from coactivity.schema import (
    AccessTier,
    ContractError,
    Event,
    EvidenceResult,
    NullModel,
    SearchContext,
    Support,
)


@pytest.fixture
def event():
    return Event(
        "e1",
        "sensor",
        None,
        "2025-01-01T00:00:00Z",
        "sample",
        attributes={"extra": "never-export"},
        payload_fingerprint="sensitive",
    )


@pytest.fixture
def edge(event):
    return EvidenceEdge(
        "A & B",
        "C",
        EvidenceResult(
            result_id="result-a",
            capability_id="overlap",
            candidate_id="c",
            claim_ceiling="alignment",
            support=Support(episodes=1, events=1),
            null_model=NullModel(
                "fixed", preserves=("counts",), assumptions=("uniform",)
            ),
            search_context=SearchContext(),
            created_at=event.observed_time,
            software_version="v1",
            estimate=0.78,
            p_value=0.01,
            q_value=0.03,
            event_ids=(event.event_id,),
            provenance_ids=("sensor-run",),
            warnings=("coverage",),
        ),
    )


@pytest.mark.parametrize("prefix", ["=", "  +", "-", "@", "\ufeff=", "  ＝"])
def test_csv_escapes_formulas_without_exporting_attributes(event, prefix):
    value = prefix + 'SUM(1,2)"'
    text = event_csv([replace(event, actor_id=value)], columns=["actor_id", "event_id"])
    assert list(csv.reader(StringIO(text))) == [
        ["actor_id", "event_id"],
        ["'" + value, "e1"],
    ]
    assert "never-export" not in text and "sensitive" not in text


@pytest.mark.parametrize(
    "columns", [[], ["actor_id"] * 2, ["attributes"], ["payload_fingerprint"], ["=1"]]
)
def test_csv_allowlist(columns, event):
    with pytest.raises(ContractError, match="invalid_export_columns"):
        event_csv([event], columns=columns)


@pytest.mark.parametrize(
    "suffix,reader", [(".graphml", nx.read_graphml), (".gexf", nx.read_gexf)]
)
def test_evidence_graph_round_trip(tmp_path, edge, suffix, reader):
    other = replace(
        edge, result=replace(edge.result, result_id="result-b", p_value=0.012)
    )
    path = tmp_path / ("pairs" + suffix)
    write_graph([edge, other], path, directed=True)
    graph = reader(path)
    assert graph.is_directed()
    assert graph.number_of_edges(edge.source, edge.target) == 2
    decoded = {}
    for _, _, attrs in graph.edges(data=True):
        assert attrs["edge_class"] == "inferred"
        decoded[attrs["result_id"]] = EvidenceResult.from_dict(
            json.loads(attrs["evidence_json"])
        )
    assert decoded == {"result-a": edge.result, "result-b": other.result}


def test_reject_duplicate_result_or_namespace_collision(edge):
    with pytest.raises(ContractError, match="duplicate_edge_result"):
        evidence_graph([edge, edge])
    with pytest.raises(ContractError, match="mixed_graph_namespaces"):
        evidence_graph(
            [edge, replace(edge, result=replace(edge.result, namespace="other"))]
        )


def test_html_escapes_all_labels_and_evidence(edge, event):
    hostile = '</pre><script src="//invalid"></script><img src=x onerror=alert(1)>'
    html = offline_html(
        [
            replace(
                edge, target=hostile, result=replace(edge.result, warnings=(hostile,))
            )
        ],
        [replace(event, actor_id=hostile)],
    )
    assert "<script" not in html and "<img" not in html and "<a " not in html
    assert html.count("&lt;script") == 3 and "default-src 'none'" in html
    assert "never-export" not in html and "sensitive" not in html
    assert "<details>" in html and "<td>Unknown</td>" in html and "<td>e1</td>" in html


def test_report_checks_all_references_and_access(edge, event):
    high = AccessTier.AUTHORIZED_FIRST_PARTY
    private = replace(event, access_tier=high)
    with pytest.raises(ContractError, match="missing_report_event"):
        offline_html([edge], [replace(event, namespace="other")])
    with pytest.raises(ContractError, match="duplicate_report_event"):
        offline_html([edge], [event, event])
    with pytest.raises(ContractError, match="access_denied"):
        event_csv([private], columns=["event_id"])
    with pytest.raises(ContractError, match="access_denied"):
        offline_html([edge], [private], max_access=high)
    private_edge = replace(edge, result=replace(edge.result, access_tier=high))
    with pytest.raises(ContractError, match="access_denied"):
        evidence_graph([private_edge])
    assert high.value in offline_html([private_edge], [private], max_access=high)


@pytest.mark.parametrize("prefix", ["\t", "\r", "\n", " \t="])
def test_csv_control_prefix(prefix):
    from coactivity.exports import _cell

    assert _cell(prefix + "text") == "'" + prefix + "text"
