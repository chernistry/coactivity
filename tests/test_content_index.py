from dataclasses import replace
from itertools import combinations
import json
import random

import networkx as nx
import pytest

from coactivity.content import token_jaccard
from coactivity.content_index import (
    IndexLimits,
    PriorControl,
    indexed_content_candidates,
)
from coactivity.plugins import PluginSpec
from coactivity.schema import AccessTier, ContractError, SCHEMA_VERSION, TimeQuality
from tests.test_content import sample


MEDIA = PluginSpec(
    "synthetic64", "1", SCHEMA_VERSION, ("one extractor per run",), "Apache-2.0"
)


def origins(rows):
    return {row.event_id: "source-" + row.event_id for row in rows}


@pytest.mark.parametrize(
    "threshold,radius", [(1, 0), (0.8, 3), (2 / 3, 4), (1 / 3, 7), (0.01, 63)]
)
def test_seeded_exact_text_and_media_differential(threshold, radius):
    rng = random.Random(638)
    rows, texts, hashes = [], {}, {}
    bases = [rng.getrandbits(64) for _ in range(9)]
    for i in range(80):
        key = f"item-{i:02d}"
        rows.append(sample(key, i, str(i % 9) if i % 3 == 0 else None))
        if i % 5:
            texts[key] = " ".join(rng.sample("abcdeＡＧαβγδε", rng.randint(0, 10)))
        if i % 4:
            bits = rng.sample(range(64), rng.randint(0, 6))
            code = bases[i % len(bases)] ^ sum(1 << bit for bit in bits)
            hashes[key] = f"{code:016x}"
    args = dict(
        source_ids=origins(rows),
        texts=texts,
        min_similarity=threshold,
        media_hashes=hashes,
        media_spec=MEDIA,
        max_hamming=radius,
        audit=True,
    )
    run = indexed_content_candidates(rows, **args)
    assert indexed_content_candidates(reversed(rows), **args) == run

    oracle = {}
    for left, right in combinations(rows, 2):
        a, b = left.event_id, right.event_id
        scores = {}
        if (
            left.payload_fingerprint
            and left.payload_fingerprint == right.payload_fingerprint
        ):
            scores["exact_fingerprint"] = 1.0
        similarity = token_jaccard(texts.get(a, ""), texts.get(b, ""))
        if similarity >= threshold:
            scores["token_jaccard"] = similarity
        if a in hashes and b in hashes:
            x, y = (f"{int(hashes[k], 16):064b}" for k in (a, b))
            distance = sum(p != q for p, q in zip(x, y))
            if distance <= radius:
                scores["media_hamming64"] = 1 - distance / 64
        if scores:
            oracle[a, b] = scores

    assert {
        m.event_ids: {s.method: s.similarity for s in m.signals} for m in run.matches
    } == oracle
    assert len(run.lineage) == len(oracle)
    assert run.audit.eligible_pairs == 3160
    assert run.audit.reference_matches == run.audit.recovered_matches == len(oracle)
    assert run.audit.recall == 1.0


def test_float_boundary_prefix_cannot_drop_common_words():
    # ceil(0.14 * 100) would require 15 common tokens rather than 14.
    rows = [sample(k, i, None) for i, k in enumerate("abc")]
    words = [f"word{i}" for i in range(100)]
    short = " ".join(words[:14])
    run = indexed_content_candidates(
        rows,
        source_ids=origins(rows),
        texts={"a": " ".join(words), "b": short, "c": short},
        min_similarity=0.14,
        audit=True,
    )
    assert run.audit.reference_matches == 3 and run.audit.recall == 1.0


def test_sparse_index_avoids_all_pairs_and_omits_unavailable_modalities():
    rows = [sample(str(i), i, None) for i in range(5000)]
    texts = {row.event_id: f"generic template token{row.event_id}" for row in rows}
    run = indexed_content_candidates(
        rows,
        source_ids=origins(rows),
        texts=texts,
        limits=IndexLimits(max_pairs=0),
    )
    assert run.matches == () and run.candidate_pairs == 0
    assert run.work_units == len(rows)
    assert run.audit is None

    tiny = rows[:3]
    run = indexed_content_candidates(
        tiny, source_ids=origins(tiny), texts={"0": "  ", "1": "!!!"}, audit=True
    )
    assert all(not p.methods for p in run.publications)
    assert run.audit.reference_matches == 0 and run.audit.recall is None


def test_known_provenance_tree_retains_ambiguity_and_skips_shared_origin():
    parents = {"branch": "root", "sibling": "root", "leaf": "branch"}
    rows = [
        replace(
            sample(k, t, None), parent_event_ids=(parents[k],) if k in parents else ()
        )
        for k, t in [
            ("root", 0),
            ("branch", 2),
            ("sibling", 2),
            ("leaf", 3),
            ("mirror", 4),
        ]
    ]
    sources = origins(rows)
    sources["mirror"] = sources["root"]
    texts = {
        "root": "a b c d",
        "mirror": "a b c d",
        "branch": "a b c d e",
        "sibling": "a b c d f",
        "leaf": "a b c d e g",
    }
    run = indexed_content_candidates(rows, source_ids=sources, texts=texts, audit=True)
    graph = nx.DiGraph((e.earlier_event_id, e.later_event_id) for e in run.lineage)
    assert nx.is_directed_acyclic_graph(graph)
    assert set(graph.edges) == {(p, c) for c, p in parents.items()}
    assert all(
        e.status == "candidate_only" and "shared_upstream" in e.alternatives
        for e in run.lineage
    )
    assert run.audit.eligible_pairs == 6 and run.audit.recall == 1
    root = next(p for p in run.publications if p.source_id == sources["root"])
    assert root.event_ids == ("root", "mirror")
    assert root.provenance_ids == ("p-root", "p-mirror")
    assert all(m.control.status == "missing_stratum" for m in run.matches)
    assert all("mirror" not in m.event_ids for m in run.matches)


def test_campaign_template_has_no_rarity_or_unique_predecessor():
    # Three independent stores react to the same campaign. A mirrored listing
    # and repeated observations of a store contribute no independent support.
    rows = [sample(key, i) for i, key in enumerate(("a", "b", "c", "mirror", "retry"))]
    sources = origins(rows)
    sources["mirror"] = sources["retry"] = sources["a"]
    run = indexed_content_candidates(
        rows,
        source_ids=sources,
        texts=dict.fromkeys(sources, "weekend offer"),
        media_hashes=dict.fromkeys(sources, "0001020304050607"),
        media_spec=MEDIA,
        strata=dict.fromkeys(sources, ("theme", "mailing")),
        limits=IndexLimits(max_pairs=3),
        audit=True,
    )
    assert len(run.publications) == run.fingerprinted_sources == 3
    assert run.candidate_pairs == len(run.matches) == 3
    assert all(len(m.signals) == 3 for m in run.matches)
    assert all(
        s.rarity_weight == s.weighted_similarity == 0
        for m in run.matches
        for s in m.signals
    )
    assert all(
        e.status == "candidate_only" and "common_template" in e.alternatives
        for e in run.lineage
    )
    assert [m.control for m in run.matches if m.event_ids[1] == "c"] == [
        PriorControl("matched", 1, 1, 1.0),
        PriorControl("matched", 1, 1, 1.0),
    ]
    assert run.matches[0].control == PriorControl("no_other_sources")
    only_mirrors = indexed_content_candidates(
        rows, source_ids=dict.fromkeys(sources, "one")
    )
    assert len(only_mirrors.publications) == 1
    assert not only_mirrors.matches and not only_mirrors.lineage


def test_control_excludes_future_unknown_different_and_missing_content():
    rows = [
        sample(k, t, None)
        for k, t in [
            ("a", 2),
            ("b", 1),
            ("c", 0),
            ("d", 3),
            ("e", 4),
            ("f", 5),
            ("g", 6),
            ("h", 7),
            ("i", 8),
            ("j", 9),
            ("k", 5),
        ]
    ]
    rows[2] = replace(rows[2], time_quality=TimeQuality("batch"))
    sources = origins(rows)
    sources["b"] = sources["k"]
    texts = dict.fromkeys(sources, "common offer")
    texts.update(b="distinct", k="another")
    del texts["d"]
    strata = dict.fromkeys(sources, ("theme", "mailing"))
    strata["e"] = ("other", "mailing")
    strata["f"] = ("theme", "flyer")
    del strata["g"]
    run = indexed_content_candidates(
        rows, source_ids=sources, texts=texts, strata=strata
    )
    matches = {m.event_ids: m for m in run.matches}
    assert matches["a", "i"].control == PriorControl("matched", 2, 1, 0.5)
    assert (
        matches["a", "e"].control.status
        == matches["a", "f"].control.status
        == "different_strata"
    )
    assert matches["a", "g"].control.status == "missing_stratum"
    (signal,) = matches["a", "i"].signals
    assert signal.available_sources == 9
    assert signal.matching_sources == (8, 8)
    assert signal.weighted_similarity == pytest.approx(1 / 9)


def test_ties_coarse_and_incomplete_first_clocks_preserve_undirected_matches():
    rows = [
        replace(sample("a", 0), time_quality=TimeQuality("event", 2)),
        sample("b", 1),
        sample("c", 2),
        sample("d", 2),
        sample("e", 4),
        replace(sample("f", 9), time_quality=TimeQuality("inferred")),
        replace(sample("g", 3), event_time=None, time_quality=TimeQuality("unknown")),
    ]
    sources = origins(rows)
    sources["f"] = sources["e"]
    run = indexed_content_candidates(rows, source_ids=sources)
    assert run.excluded_clock_ids == ("f", "g")
    assert len(run.matches) == 15
    order = {m.event_ids: m.order for m in run.matches}
    assert order["a", "b"] == "unresolved_precision"
    assert order["c", "d"] == "tie" and order["a", "c"] == "before"
    assert order["a", "e"] == order["a", "g"] == "unresolved_clock"
    assert all(
        m.control.status == "unresolved_order"
        for m in run.matches
        if m.order != "before"
    )
    assert {(e.earlier_event_id, e.later_event_id) for e in run.lineage} == {
        ("a", "c"),
        ("a", "d"),
        ("b", "c"),
        ("b", "d"),
    }


def test_enriched_media_receipts_and_boundary_without_raw_material():
    rows = [
        replace(sample(k, i, None), access_tier=AccessTier.ENRICHED_PUBLIC)
        for i, k in enumerate("abc")
    ]
    codes = {"a": "1234567890abcde0", "b": "1234567890ABCDEF", "c": "1234567890abcdff"}
    run = indexed_content_candidates(
        rows,
        source_ids=origins(rows),
        media_hashes=codes,
        media_spec=MEDIA,
        texts={"a": "opaqueText"},
        strata={"a": ("hidden", "template")},
        audit=True,
    )
    assert run.access_tier == AccessTier.ENRICHED_PUBLIC
    assert run.media_spec == MEDIA
    assert run.candidate_pairs == 3 and len(run.lineage) == 2
    assert run.lineage[0].similarity == 1 - 4 / 64
    assert run.lineage[0].provenance_ids == ("p-a", "p-b")
    serialized = json.dumps(run.to_dict(), allow_nan=False)
    assert all(
        value not in serialized for value in (*codes.values(), "opaqueText", "hidden")
    )


def test_limits_fail_closed_without_truncation():
    rows = [sample("a", 1), sample("b", 2)]
    for options, pattern in [
        (dict(limits=IndexLimits(max_events=1)), "event_limit"),
        (dict(limits=IndexLimits(max_pairs=0)), "pair_limit"),
        (dict(limits=IndexLimits(max_work=2)), "work_limit"),
        (dict(limits=IndexLimits(max_text_chars=1), texts={"a": "ab"}), "text_limit"),
        (
            dict(
                limits=IndexLimits(max_work=5),
                strata={"a": ("t", "c"), "b": ("t", "c")},
            ),
            "work_limit",
        ),
    ]:
        with pytest.raises(ContractError, match=pattern):
            indexed_content_candidates(iter(rows), source_ids=origins(rows), **options)
    with pytest.raises(ContractError, match="audit_pair_limit"):
        indexed_content_candidates(
            [rows[0], sample("b", 2, None)],
            source_ids=origins(rows),
            audit=True,
            limits=IndexLimits(max_pairs=0),
        )
    with pytest.raises(ContractError, match="index_limit"):
        IndexLimits(max_events=False)


def test_sidecars_scope_and_parameters_fail_closed():
    row = sample("a", 0)
    for bad in [
        replace(row, access_tier=AccessTier.AUTHORIZED_FIRST_PARTY),
        replace(row, event_id="b", namespace="other"),
        replace(row, event_id="b", layer="other"),
        replace(row, event_id="b", access_tier="enriched_public"),
        row,
    ]:
        with pytest.raises(ContractError):
            rows = (
                [bad]
                if bad.access_tier == AccessTier.AUTHORIZED_FIRST_PARTY
                else [row, bad]
            )
            indexed_content_candidates(rows, source_ids=origins(rows))
    for opts in [
        {"texts": {"external": "x"}},
        {"texts": {"a": 3}},
        {"max_hamming": True},
        {"max_hamming": 64},
        {"max_hamming": -1},
        {"audit": 1},
        {"strata": {"a": ("t", "")}},
        {"strata": {"a": "t"}},
        {"min_similarity": float("nan")},
        {"min_similarity": False},
        {"media_hashes": {"a": "0123456789abcdef"}},
        {"media_hashes": {"a": "raw-private-value"}, "media_spec": MEDIA},
    ]:
        with pytest.raises(ContractError, match="^invalid_") as exc:
            indexed_content_candidates([row], source_ids=origins([row]), **opts)
        assert "raw-private-value" not in str(exc.value)


def test_chain_scoring_uses_neighborhoods_without_transitive_merging():
    rows = [sample(k, i, None) for i, k in enumerate("abcde")]
    texts = {"a": "x y", "b": "x y z", "c": "y z", "d": "unrelated"}
    run = indexed_content_candidates(
        rows, source_ids=origins(rows), texts=texts, min_similarity=2 / 3, audit=True
    )
    matches = {m.event_ids: m.signals[0] for m in run.matches}
    assert set(matches) == {("a", "b"), ("b", "c")}
    assert matches["a", "b"].matching_sources == (2, 3)
    assert matches["b", "c"].matching_sources == (3, 2)
    for signal in matches.values():
        assert signal.available_sources == 4
        assert signal.weighted_similarity == pytest.approx(1 / 6)


def test_audit_detects_a_missing_index_hit(monkeypatch):
    rows = [sample("a", 1), sample("b", 2)]
    monkeypatch.setattr("coactivity.content_index._candidates", lambda *args: ())
    run = indexed_content_candidates(rows, source_ids=origins(rows), audit=True)
    assert run.audit.reference_matches == 1
    assert run.audit.recovered_matches == 0
    assert run.audit.recall == 0
