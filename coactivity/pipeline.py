"""One deterministic offline path from accepted events to explained results."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import io
import json
import hashlib
from importlib import resources
import platform
from pathlib import Path
from types import MappingProxyType

from coactivity._version import __version__
from coactivity.candidates import discover_candidates
from coactivity.exports import EvidenceEdge, _cell, evidence_graph, offline_html
from coactivity.ingest import IngestResult, InputLimitError, normalize_events
from coactivity.interchange import _check_access, _private_output
from coactivity.order import order_run
from coactivity.provenance import canonical_json, content_hash, make_record, stable_id
from coactivity.schema import AccessTier, ContractError, Event, EvidenceResult, NullModel, SearchContext, Support

RUN_SCHEMA = "coactivity.run/v1"
MAX_MANIFEST_BYTES = 64 * 1024 * 1024


def _implementation_hash():
    package = resources.files("coactivity")
    sources = {name: hashlib.sha256(package.joinpath(name).read_bytes()).hexdigest()
               for name in ("pipeline.py", "stream.py", "_incremental.py", "candidates.py", "order.py", "schema.py", "provenance.py", "ingest.py", "_reference.py", "core/stats_utils.py")}
    return content_hash(sources)


def _runtime():
    import numpy
    import scipy
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}


@dataclass(frozen=True)
class AnalysisBundle:
    ingestion: IngestResult
    candidates: object
    order: object
    results: tuple[EvidenceResult, ...]
    edges: tuple[EvidenceEdge, ...]
    provenance: tuple
    parameters: dict

    def __post_init__(self):
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))

    def to_graph(self, *, max_access=AccessTier.PUBLIC):
        graph = evidence_graph(self.edges, max_access=max_access)
        for event in self.ingestion.events:
            _check_access(event, max_access)
            graph.add_node(event.actor_id)
        return graph

    def evidence_table(self, *, max_access=AccessTier.PUBLIC) -> list[dict]:
        for result in self.results:
            _check_access(result, max_access)
        endpoints = {edge.result.result_id: (edge.source, edge.target) for edge in self.edges}
        return [dict(result_id=result.result_id, capability=result.capability_id,
                     actor_a=endpoints.get(result.result_id, (None, None))[0],
                     actor_b=endpoints.get(result.result_id, (None, None))[1],
                     claim_ceiling=result.claim_ceiling.value, estimate=result.estimate,
                     p_value=result.p_value, q_value=result.q_value, episodes=result.support.episodes,
                     events=result.support.events, warnings=";".join(result.warnings)) for result in self.results]

    def explain(self, result_id: str, *, max_access=AccessTier.PUBLIC) -> dict:
        result = next((item for item in self.results if item.result_id == result_id), None)
        if result is None:
            raise ContractError("unknown_result_id")
        _check_access(result, max_access)
        events = {event.event_id: event for event in self.ingestion.events}
        for key in result.event_ids:
            _check_access(events[key], max_access)
        return {"result": result.to_dict(), "events": [events[key].to_dict() for key in result.event_ids]}

    def manifest(self, *, max_access=AccessTier.PUBLIC) -> dict:
        for record in (*self.ingestion.events, *self.results):
            _check_access(record, max_access)
        body = dict(schema_version=RUN_SCHEMA, software_version=__version__,
                    implementation_hash=_implementation_hash(), runtime=_runtime(),
                    parameters=dict(self.parameters), events=[event.to_dict() for event in self.ingestion.events],
                    results=[result.to_dict() for result in self.results],
                    edges=[dict(source=edge.source, target=edge.target, result_id=edge.result.result_id) for edge in self.edges],
                    provenance=[record.to_dict() for record in self.provenance])
        return dict(body, content_hash=content_hash(body))

    def write(self, directory, *, max_access=AccessTier.PUBLIC) -> dict:
        """Create a fresh review bundle. No filenames are taken from event fields."""
        manifest = self.manifest(max_access=max_access)
        directory = Path(directory)
        if directory.exists() or directory.is_symlink():
            raise ContractError("output_directory_must_be_new")
        serialized = canonical_json(manifest) + "\n"
        if len(serialized.encode("utf-8")) > MAX_MANIFEST_BYTES:
            raise InputLimitError("manifest_byte_limit_exceeded")
        outputs = {
            "manifest.json": serialized,
            "events.jsonl": "".join(canonical_json(event)+"\n" for event in self.ingestion.events),
            "evidence.jsonl": "".join(canonical_json(result)+"\n" for result in self.results),
            "report.html": offline_html(self.edges, self.ingestion.events, max_access=max_access),
            "diagnostics.json": canonical_json({"input_rows": self.ingestion.input_rows,
                "rejected": self.ingestion.rejected, "duplicate_observations": self.ingestion.duplicates,
                "warnings": self.ingestion.warnings})+"\n",
        }
        stream = io.StringIO(newline="")
        columns = ("result_id", "capability", "actor_a", "actor_b", "claim_ceiling", "estimate", "p_value", "q_value", "episodes", "events", "warnings")
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL)
        writer.writerow(columns)
        for row in self.evidence_table(max_access=max_access):
            writer.writerow(_cell(row[key]) for key in columns)
        outputs["evidence.csv"] = stream.getvalue()
        # Complete validation and rendering before reserving a new directory.
        directory.mkdir(mode=0o700, parents=False)
        for name, payload in outputs.items():
            with _private_output(directory/name) as destination:
                destination.write(payload.encode("utf-8"))
        import networkx as nx
        with _private_output(directory/"graph.graphml") as destination:
            nx.write_graphml(self.to_graph(max_access=max_access), destination)
        return {"files": sorted([*outputs, "graph.graphml"]), "content_hash": manifest["content_hash"]}


def analyze_events(rows, *, window_seconds=300, min_support=2, seed=7,
                   column_mapping=None, attribute_allowlist=(), max_rows=1_000_000,
                   max_comparisons=500_000) -> AnalysisBundle:
    """Discover shared objects and test all eligible episode-order pairs.

    Candidate windows never screen the order-test family. Order results retain
    fair-sign assumptions and BY adjustment. Neither result establishes an
    interaction, common management, intent or responsibility.
    """
    if type(seed) is not int or seed < 0:
        raise ContractError("invalid_seed")
    from coactivity.core.stats_utils import validate_integer
    try:
        min_support = validate_integer(min_support, "min_support", minimum=1)
    except (TypeError, ValueError):
        raise ContractError("invalid_min_support") from None
    if type(max_rows) is not int or max_rows < 1:
        raise ContractError("invalid_max_rows")
    ingestion = rows if isinstance(rows, IngestResult) else normalize_events(
        rows, column_mapping=column_mapping, attribute_allowlist=attribute_allowlist, max_rows=max_rows)
    events = ingestion.events
    if len(events) > max_rows:
        raise InputLimitError("input_row_limit_exceeded")
    if any(not isinstance(event, Event) for event in events):
        raise ContractError("analysis_requires_normalized_events")
    if len({(event.namespace, event.event_id) for event in events}) != len(events):
        raise ContractError("analysis_requires_unique_event_ids")
    canonical = tuple(sorted(events, key=lambda event: (event.namespace, event.event_time or datetime.max.replace(tzinfo=timezone.utc), event.event_id)))
    if canonical != events:
        events = canonical
        ingestion = IngestResult(events, ingestion.rejected, ingestion.duplicates, ingestion.warnings, ingestion.input_rows)
    scopes = {(event.namespace, event.layer, event.source_system) for event in events}
    if len(scopes) > 1:
        raise ContractError("analysis_requires_one_namespace_layer_and_source")
    candidates = discover_candidates(events, window_seconds=window_seconds, max_comparisons=max_comparisons)
    parameters = dict(window_seconds=float(window_seconds), min_support=min_support, seed=seed, max_comparisons=max_comparisons)
    ordering = order_run(events, min_support=min_support, fdr_method="by", max_comparisons=max_comparisons)
    return _assemble_bundle(ingestion, candidates, ordering, parameters)


def _assemble_bundle(ingestion, candidates, ordering, parameters):
    """Render canonical accepted events and completed statistics from either engine."""
    events = ingestion.events
    seed = parameters["seed"]
    window_seconds = parameters["window_seconds"]
    min_support = parameters["min_support"]
    tiers = (AccessTier.PUBLIC, AccessTier.ENRICHED_PUBLIC, AccessTier.AUTHORIZED_FIRST_PARTY)
    tier = max((event.access_tier for event in events), key=tiers.index, default=AccessTier.PUBLIC)
    namespace = events[0].namespace if events else "local"
    # The snapshot timestamp is reproducible. A wall-clock execution log is a
    # separate local receipt, not part of a scientific result's identity.
    created = max((event.observed_time for event in events), default=datetime(1970, 1, 1, tzinfo=timezone.utc))
    snapshot = make_record("accepted_event_snapshot", {}, [], [event.to_dict() for event in events], access_tier=tier)
    results, edges = [], []
    # Stop a dense run before building an unbounded result list. This is a
    # lower bound, completed by the exact UTF-8 check in write().
    evidence_bytes = 0

    def add(*, capability, candidate, actors=None, **data):
        base = dict(capability_id=capability, candidate_id=candidate, created_at=created,
                    software_version=__version__, deterministic_seed=seed, access_tier=tier,
                    namespace=namespace, provenance_ids=(snapshot.provenance_id,), **data)
        result = EvidenceResult(result_id=stable_id("result", base), **base)
        nonlocal evidence_bytes
        evidence_bytes += len(canonical_json(result).encode("utf-8"))
        if evidence_bytes > MAX_MANIFEST_BYTES:
            raise InputLimitError("manifest_byte_limit_exceeded")
        results.append(result)
        if actors:
            edges.append(EvidenceEdge(actors[0], actors[1], result))

    for pair in candidates.pairs:
        add(capability="CAP-CANDIDATE", candidate=pair.candidate_id, actors=(pair.actor_a, pair.actor_b),
            claim_ceiling="alignment",
            estimate=float(len(pair.evidence)), event_ids=pair.event_ids,
            support=Support(episodes=pair.episode_count, events=len(pair.event_ids), actors=2, objects=pair.object_count),
            null_model=NullModel("not_tested", parameters={"rarity_score": pair.rarity_score}),
            search_context=SearchContext(windows_tested=(float(window_seconds),), features_tested=("exact_object_temporal_join",), candidates_tested=len(candidates.pairs)),
            alternatives=({"hypothesis": "common exposure or shared schedule", "test_status": "not_tested", "evidence_result_ids": []},),
            warnings=candidates.warnings)
    index = {event.event_id: event for event in events}
    for pair in ordering.pairs:
        warnings = set(pair.warnings) | {"fair_order_does_not_control_actor_speed_or_exposure"}
        if pair.support < max(min_support, 2):
            warnings.add("insufficient_support")
        event_ids = tuple(sorted(set(pair.event_ids)))
        candidate = stable_id("pair", {"namespace": namespace, "actors": [pair.actor_a, pair.actor_b]})
        add(capability="CAP-ORDER", candidate=candidate, actors=(pair.actor_a, pair.actor_b),
            claim_ceiling="alignment" if pair.support >= max(min_support, 2) else "none", estimate=pair.consistency,
            effect_size=None if pair.consistency is None else pair.consistency-pair.expected_null,
            p_value=pair.pvalue, q_value=pair.qvalue, event_ids=event_ids,
            support=Support(episodes=pair.support, events=len(event_ids), actors=2,
                objects=len({obj for identifier in event_ids for obj in index[identifier].objects})),
            null_model=NullModel("independent_fair_order", parameters={"first_count": pair.x, "n_ties": pair.n_ties, "duplicate_count": pair.duplicate_count, "min_support": min_support, "expected_consistency": pair.expected_null},
                preserves=("pair_episode_membership", "untied_support"),
                assumptions=("independent_episodes", "exchangeable_fair_order_conditional_on_support", "episodes_specified_before_order_inspection")),
            search_context=SearchContext(features_tested=("first_event_order",), candidates_tested=pair.family_size, correction="by"),
            alternatives=({"hypothesis": "stable actor speed or shared exposure", "test_status": "not_tested", "evidence_result_ids": []},),
            warnings=tuple(sorted(warnings)))
    missing = [event for event in events if not event.usable_event_time]
    if missing:
        warnings = {"unusable_event_time", "no_event_time_burst_estimate"}
        if len(missing) > 1 and len({event.observed_time for event in missing}) == 1:
            warnings.add("observation_time_burst")
        add(capability="CAP-INGEST", candidate="time-coverage", claim_ceiling="none", estimate=None,
            event_ids=tuple(event.event_id for event in missing),
            support=Support(events=len(missing), actors=len({event.actor_id for event in missing})),
            null_model=NullModel("not_tested"), search_context=SearchContext(features_tested=("event_time_coverage",)),
            warnings=tuple(sorted(warnings)))
    analysis = make_record("event_analysis", parameters, [[event.to_dict() for event in events]],
                           [result.to_dict() for result in results], parents=(snapshot.provenance_id,), access_tier=tier)
    return AnalysisBundle(ingestion, candidates, ordering, tuple(results), tuple(edges), (snapshot, analysis), parameters)


def replay_manifest(manifest: dict, *, max_access=AccessTier.PUBLIC, max_rows=1_000_000, max_comparisons=500_000) -> AnalysisBundle:
    """Replay an accepted-event snapshot, never execute code from a manifest."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != RUN_SCHEMA:
        raise ContractError("unsupported_run_schema")
    if set(manifest) != {"schema_version", "software_version", "implementation_hash", "runtime", "parameters", "events", "results", "edges", "provenance", "content_hash"}:
        raise ContractError("invalid_manifest_fields")
    if not isinstance(manifest["events"], list):
        raise ContractError("invalid_manifest_events")
    if type(max_rows) is not int or max_rows < 1 or type(max_comparisons) is not int or max_comparisons < 1:
        raise ContractError("invalid_replay_limits")
    if len(manifest["events"]) > max_rows:
        raise InputLimitError("replay_row_limit_exceeded")
    if manifest.get("software_version") != __version__:
        raise ContractError("replay_requires_recorded_software_version")
    if manifest["implementation_hash"] != _implementation_hash() or manifest["runtime"] != _runtime():
        raise ContractError("replay_requires_recorded_code_and_runtime")
    body = {key: value for key, value in manifest.items() if key != "content_hash"}
    if content_hash(body) != manifest.get("content_hash"):
        raise ContractError("manifest_hash_mismatch")
    parameters = manifest.get("parameters")
    if not isinstance(parameters, dict) or set(parameters) != {"window_seconds", "min_support", "seed", "max_comparisons"}:
        raise ContractError("invalid_replay_parameters")
    if type(parameters["max_comparisons"]) is not int or parameters["max_comparisons"] < 1 or parameters["max_comparisons"] > max_comparisons:
        raise InputLimitError("replay_comparison_limit_exceeded")
    events = tuple(Event.from_dict(row) for row in manifest["events"])
    for event in events:
        _check_access(event, max_access)
    ingestion = IngestResult(events, (), (), (), len(events))
    result = analyze_events(ingestion, max_rows=max_rows, **parameters)
    # Access is kept at the original maximum; replay does not grant export.
    if result.manifest(max_access=max_access) != manifest:
        raise ContractError("replayed_result_mismatch")
    return result


def load_manifest(path, *, max_bytes=MAX_MANIFEST_BYTES) -> dict:
    from coactivity.ingest import _read_text, _unique_object
    try:
        return json.loads(_read_text(path, max_bytes), object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise ContractError("invalid_manifest_json") from None
