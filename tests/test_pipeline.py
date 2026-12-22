import copy
import json
from pathlib import Path
import subprocess
import sys

import networkx as nx
import pytest

from coactivity import analyze_events, replay_manifest
from coactivity.cli import demo_rows, main
from coactivity.provenance import canonical_json
from coactivity.schema import ContractError


def test_one_call_explains_three_unanimous_incidents():
    bundle = analyze_events(demo_rows())
    order = next(result for result in bundle.results if result.capability_id == "CAP-ORDER")
    assert order.support.episodes == 3 and order.estimate == 1
    assert order.p_value == order.q_value == 0.25
    assert order.effect_size == pytest.approx(0.25)
    assert len(bundle.to_graph()) == 2
    assert len(bundle.explain(order.result_id)["events"]) == 6
    assert bundle.evidence_table()[1]["p_value"] == 0.25
    assert order.claim_ceiling == "alignment"


def test_replay_determinism_row_order_and_duplicates():
    rows = demo_rows()
    a = analyze_events(rows)
    b = analyze_events(list(reversed(rows)) + rows)
    assert canonical_json(a.manifest()) == canonical_json(b.manifest())
    assert replay_manifest(a.manifest()).manifest() == a.manifest()
    assert len(b.ingestion.duplicates) == 6
    with pytest.raises(TypeError):
        a.parameters["seed"] = 1
    bad = copy.deepcopy(a.manifest())
    bad["results"][0]["estimate"] = 400
    with pytest.raises(ContractError, match="manifest_hash_mismatch"):
        replay_manifest(bad)


def test_changed_fact_missing_clock_and_singleton():
    rows = demo_rows()
    for row in rows:
        row["event_time"] = None
        row["observed_time"] = "2031-02-05T00:00:00Z"
        row["time_quality"] = {"kind": "batch"}
    bundle = analyze_events(rows)
    assert not bundle.candidates.pairs and not bundle.order.pairs
    result, = bundle.results
    assert result.claim_ceiling == "none" and result.estimate is None
    assert "observation_time_burst" in result.warnings
    single = analyze_events(demo_rows()[:2])
    order = next(result for result in single.results if result.capability_id == "CAP-ORDER")
    assert order.claim_ceiling == "none" and "insufficient_support" in order.warnings


def test_cli_and_python_write_same_result(tmp_path, capsys):
    path = tmp_path / "raw.jsonl"
    path.write_text("".join(json.dumps(row)+"\n" for row in demo_rows()))
    output = tmp_path / "cli"
    assert main(["analyze", str(path), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    manifest = json.loads((output/"manifest.json").read_text())
    assert manifest == analyze_events(demo_rows()).manifest()
    assert report["accepted_events"] == 6 and report["rejected_rows"] == 0
    assert main(["replay", str(output/"manifest.json")]) == 0
    graph = nx.read_graphml(output/"graph.graphml")
    assert graph.number_of_edges() == 2
    assert "Full evidence record" in (output/"report.html").read_text()
    assert main(["demo", "--output", str(output)]) == 2


def test_no_first_party_default_export(tmp_path):
    rows = demo_rows()
    rows[0]["access_tier"] = "authorized_first_party"
    bundle = analyze_events(rows)
    assert all(result.access_tier == "authorized_first_party" for result in bundle.results)
    for operation in (bundle.to_graph, bundle.manifest, bundle.evidence_table,
                      lambda: bundle.explain(bundle.results[0].result_id), lambda: bundle.write(tmp_path/"export")):
        with pytest.raises(ContractError, match="export_access_denied"):
            operation()
    assert not (tmp_path/"export").exists()


def test_cli_redaction_and_entrypoint(tmp_path, capsys):
    assert main(["analyze", "private-file-name.jsonl", "--output", str(tmp_path/"out")]) == 2
    assert "private-file-name" not in capsys.readouterr().err
    assert main(["demo", "--private-value"]) == 2
    assert "private-value" not in capsys.readouterr().err
    process = subprocess.run([sys.executable, "-m", "coactivity", "demo", "--output", str(tmp_path/"module")],
                             check=True, capture_output=True, text=True)
    assert json.loads(process.stdout)["accepted_events"] == 6
    assert Path(tmp_path/"module"/"manifest.json").is_file()


def test_wider_candidate_window_does_not_select_order_family():
    a = analyze_events(demo_rows(), window_seconds=1)
    b = analyze_events(demo_rows(), window_seconds=600)
    assert not a.candidates.pairs and b.candidates.pairs
    ao = [result for result in a.results if result.capability_id == "CAP-ORDER"]
    bo = [result for result in b.results if result.capability_id == "CAP-ORDER"]
    assert ao == bo


def test_direct_ingestion_does_not_bypass_limits():
    from coactivity.ingest import IngestResult, InputLimitError, normalize_events
    ingest = normalize_events(demo_rows())
    with pytest.raises(InputLimitError):
        analyze_events(ingest, max_rows=1)
    with pytest.raises(ContractError, match="unique_event_ids"):
        analyze_events(IngestResult(ingest.events*2, (), (), (), 12))
    with pytest.raises(ValueError, match="comparison"):
        analyze_events(ingest, window_seconds=0, max_comparisons=1)


def test_rehashed_malformed_manifest_is_typed_error():
    from coactivity.provenance import content_hash
    manifest = analyze_events(demo_rows()).manifest()
    manifest.pop("events")
    manifest["content_hash"] = content_hash({k: v for k, v in manifest.items() if k != "content_hash"})
    with pytest.raises(ContractError, match="invalid_manifest_fields"):
        replay_manifest(manifest)


def test_pipeline_minimum_is_validated_without_raw_errors():
    import numpy as np
    for value in (0, True, "private-value"):
        with pytest.raises(ContractError, match="invalid_min_support"):
            analyze_events(demo_rows(), min_support=value)
    assert analyze_events(demo_rows(), min_support=np.int64(2)).manifest()


def test_untrusted_replay_cannot_expand_resource_limits():
    from coactivity.provenance import content_hash
    manifest = analyze_events(demo_rows()).manifest()
    manifest["parameters"]["max_comparisons"] = 10**1000
    manifest["content_hash"] = content_hash({k: v for k, v in manifest.items() if k != "content_hash"})
    with pytest.raises(ContractError, match="comparison_limit"):
        replay_manifest(manifest)
    with pytest.raises(ContractError, match="invalid_window"):
        analyze_events(demo_rows(), window_seconds=10**1000)


def test_graph_file_keeps_isolated_actors(tmp_path):
    rows = demo_rows()
    for row in rows:
        row["event_time"] = None
        row["time_quality"] = {"kind": "batch"}
    bundle = analyze_events(rows)
    bundle.write(tmp_path/"isolates")
    graph = nx.read_graphml(tmp_path/"isolates"/"graph.graphml")
    assert set(graph.nodes) == {"dispatch", "queue"} and not graph.edges


def test_written_manifest_always_fits_replay_limit(tmp_path, monkeypatch):
    from coactivity import pipeline
    rows = demo_rows()
    rows[0]["actor_id"] = "café"
    bundle = analyze_events(rows)
    size = len((canonical_json(bundle.manifest()) + "\n").encode("utf-8"))
    monkeypatch.setattr(pipeline, "MAX_MANIFEST_BYTES", size - 1)
    with pytest.raises(pipeline.InputLimitError, match="manifest_byte_limit"):
        bundle.write(tmp_path / "oversize")
    assert not (tmp_path / "oversize").exists()
    monkeypatch.setattr(pipeline, "MAX_MANIFEST_BYTES", size)
    bundle.write(tmp_path / "fits")
    manifest = pipeline.load_manifest(tmp_path / "fits" / "manifest.json", max_bytes=size)
    assert replay_manifest(manifest).manifest() == bundle.manifest()
    monkeypatch.setattr(pipeline, "MAX_MANIFEST_BYTES", 1)
    with pytest.raises(pipeline.InputLimitError, match="manifest_byte_limit"):
        analyze_events(rows)


def test_replay_requires_explicit_access_before_recomputation(tmp_path, capsys):
    from coactivity.schema import AccessTier
    rows = demo_rows()
    rows[0]["access_tier"] = "authorized_first_party"
    bundle = analyze_events(rows)
    tier = AccessTier.AUTHORIZED_FIRST_PARTY
    manifest = bundle.manifest(max_access=tier)
    with pytest.raises(ContractError, match="export_access_denied"):
        replay_manifest(manifest)
    assert replay_manifest(manifest, max_access=tier).manifest(max_access=tier) == manifest
    path = tmp_path / "input.json"
    path.write_text(canonical_json(manifest))
    assert main(["replay", str(path)]) == 2
    output = capsys.readouterr()
    assert not output.out and json.loads(output.err) == {"error": "export_access_denied"}


@pytest.mark.parametrize("kind", [False, 0, [], {}])
def test_invalid_dotted_clocks_are_quarantined(kind):
    row = dict(demo_rows()[0], **{"time_quality.kind": kind, "time_quality.precision_ms": 0})
    bundle = analyze_events([row])
    assert len(bundle.ingestion.rejected) == 1 and not bundle.ingestion.events


def test_order_note_is_escaped_and_does_not_cherry_pick(tmp_path):
    rows = demo_rows()
    for row in rows:
        if row["actor_id"] == "dispatch":
            row["actor_id"] = "<dispatch>"
    analyze_events(rows).write(tmp_path / "one")
    report = (tmp_path / "one" / "report.html").read_text()
    assert "&lt;dispatch&gt; preceded queue in 3 of 3" in report
    assert "<dispatch>" not in report and "p = 0.25" in report
    rows += [dict(row, actor_id="monitor", event_id="extra-" + row["event_id"]) for row in rows[::2]]
    analyze_events(rows).write(tmp_path / "many")
    assert '<aside class="finding">' not in (tmp_path / "many" / "report.html").read_text()


def test_undirected_edge_order_cannot_reverse_the_observed_order():
    from coactivity.exports import EvidenceEdge, offline_html
    bundle = analyze_events(demo_rows())
    result = next(r for r in bundle.results if r.capability_id == "CAP-ORDER")
    reversed_edge = EvidenceEdge("queue", "dispatch", result)
    html = offline_html([reversed_edge], bundle.ingestion.events)
    assert "dispatch preceded queue in 3 of 3" in html
    unrelated = EvidenceEdge("queue", "other", result)
    assert " preceded " not in offline_html([unrelated], bundle.ingestion.events)
