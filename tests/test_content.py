from dataclasses import replace
from datetime import datetime, timedelta, timezone

import networkx as nx
import pytest

from coactivity.content import content_candidates, token_jaccard
from coactivity.plugins import PluginSpec
from coactivity.schema import SCHEMA_VERSION, ContractError, Event, TimeQuality


def sample(key, ms, fingerprint="common"):
    time = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=ms)
    return Event(
        key,
        "unit",
        time,
        time,
        "sample",
        payload_fingerprint=fingerprint,
        time_quality=TimeQuality("event", 1),
        provenance_id="p-" + key,
    )


def test_exact_count_uses_origins_not_rows_or_transport_systems():
    rows = [sample("a", 1), sample("b", 2), sample("c", 3), sample("d", 4, "rare")]
    origins = {"a": "X", "b": "X", "c": "Y", "d": "X"}
    run = content_candidates(rows, source_ids=origins)
    assert run == content_candidates(reversed(rows), source_ids=origins)
    common, rare = run.fingerprints
    assert run.fingerprinted_sources == common.independent_source_count == 2
    assert common.event_ids == ("a", "b", "c")
    assert common.source_prevalence == 1 and common.rarity_weight == 0
    assert rare.independent_source_count == 1 and rare.rarity_weight == 0.5
    assert {(e.earlier_event_id, e.later_event_id) for e in run.lineage} == {
        ("a", "c"),
        ("b", "c"),
    }
    assert all(
        e.status == "candidate_only" and "common_template" in e.alternatives
        for e in run.lineage
    )
    assert run.lineage[0].provenance_ids == ("p-a", "p-c")
    assert run.lineage[0].source_ids == ("X", "Y")


def test_direction_requires_resolved_order_never_observation_time():
    rows = [
        replace(sample("a", 0), time_quality=TimeQuality("event", 2)),
        sample("b", 1),
        sample("c", 2),
        sample("d", 2),
        replace(sample("x", 5), time_quality=TimeQuality("batch")),
    ]
    run = content_candidates(rows, source_ids={e.event_id: e.event_id for e in rows})
    graph = nx.DiGraph((e.earlier_event_id, e.later_event_id) for e in run.lineage)
    assert nx.is_directed_acyclic_graph(graph)
    assert ("a", "b") not in graph.edges and ("c", "d") not in graph.edges
    assert ("a", "c") in graph.edges and run.excluded_clock_ids == ("x",)


def test_near_duplicates_are_pairwise_and_text_is_omitted():
    assert token_jaccard("Ａ B b", "a c") == pytest.approx(1 / 3)
    assert token_jaccard("", "") == 0
    rows = [sample("a", 1, None), sample("b", 2, None)]
    origin = {"a": "X", "b": "Y"}
    texts = {"a": "alpha beta", "b": "alpha beta gamma"}
    run = content_candidates(rows, source_ids=origin, texts=texts, min_similarity=2 / 3)
    assert run.lineage[0].similarity == pytest.approx(2 / 3)
    assert "alpha" not in str(run.to_dict())
    assert not content_candidates(rows, source_ids=origin, texts=texts).lineage


def test_explicit_local_plugin_validates_score_and_redacts_failure():
    class Match:
        spec = PluginSpec(
            "constant", "1", SCHEMA_VERSION, ("Synthetic only",), "Apache-2.0"
        )

        def score(self, left, right):
            return 0.9

    args = dict(
        events=[sample("a", 1), sample("b", 2, None)],
        source_ids={"a": "X", "b": "Y"},
        texts={"a": "private", "b": "other"},
    )
    score = Match()
    run = content_candidates(**args, similarity=score)
    assert run.plugin == score.spec and run.lineage[0].method == "local_plugin"
    score.score = lambda a, b: float("nan")
    with pytest.raises(ContractError, match="invalid_similarity_score"):
        content_candidates(**args, similarity=score)
    score.score = lambda a, b: int(a)
    with pytest.raises(ContractError, match="^local_similarity_failed$"):
        content_candidates(**args, similarity=score)


def test_content_rejects_missing_origins_and_unbounded_or_cross_scope_runs():
    a, b = sample("a", 1), sample("b", 2)
    origins = {"a": "X", "b": "Y"}
    for rows in (
        [a, a],
        [a, replace(b, namespace="other")],
        [replace(a, access_tier="authorized_first_party")],
    ):
        with pytest.raises(ContractError):
            content_candidates(rows, source_ids=origins)
    with pytest.raises(ContractError, match="origin"):
        content_candidates([a], source_ids={})
    with pytest.raises(ContractError, match="pair_limit"):
        content_candidates([a, b], source_ids=origins, max_pairs=0)


def test_exact_groups_do_not_compare_unrelated_records_or_double_count_text_pairs():
    rows = [sample(str(i), i, str(i)) for i in range(1000)]
    sources = {e.event_id: e.event_id for e in rows}
    unique = content_candidates(rows, source_ids=sources, max_pairs=0)
    assert len(unique.fingerprints) == len(rows) and unique.lineage == ()
    rows[0] = replace(rows[0], payload_fingerprint="1")
    run = content_candidates(
        rows, source_ids=sources, texts={"0": "x", "1": "x"}, max_pairs=1
    )
    assert len(run.lineage) == 1 and run.lineage[0].method == "exact_fingerprint"
    with pytest.raises(ContractError, match="pair_limit"):
        content_candidates(
            rows, source_ids=sources, texts={"0": "x", "1": "x", "2": "x"}, max_pairs=2
        )


def test_content_requires_normalized_input():
    with pytest.raises(ContractError, match="normalized_events"):
        content_candidates([{}], source_ids={})
