"""Incremental deltas versus a fresh, accepted-event batch after every write."""

from datetime import datetime, timedelta, timezone
from itertools import combinations
import random

import pytest

from coactivity import _incremental, pipeline
from coactivity.ingest import IngestResult, InputLimitError
from coactivity.schema import AccessTier, ContractError, Event, TimeQuality
from coactivity.stream import EventLedger


START = datetime(2032, 1, 1, tzinfo=timezone.utc)
HIGH = AccessTier.AUTHORIZED_FIRST_PARTY


def sample(
    key,
    actor,
    offset=0,
    episode="run",
    objects=("x",),
    kind="event",
    precision=0,
    tier=AccessTier.PUBLIC,
):
    return Event(
        key,
        actor,
        None if offset is None else START + timedelta(milliseconds=offset),
        START + timedelta(days=1),
        "scan",
        episode_id=episode,
        object_ids=objects,
        time_quality=TimeQuality(kind, precision),
        access_tier=tier,
        namespace="synthetic",
    )


def compare(ledger, current, parameters):
    baseline = pipeline.analyze_events(
        IngestResult(tuple(current.values()), (), (), (), len(current)), **parameters
    )
    snapshot = ledger.snapshot()
    assert snapshot == baseline
    progress = ledger.progress(max_access=HIGH)
    assert progress.events == len(current)
    assert progress.order_pairs == len(baseline.order.pairs)
    assert progress.candidate_pairs == len(baseline.candidates.pairs)
    assert progress.unusable_times == baseline.candidates.excluded_time_count
    assert progress.candidate_comparisons == baseline.candidates.comparisons
    assert progress.order_comparisons == sum(
        len(p.evidence) for p in baseline.order.pairs
    )
    assert progress.object_links == sum(len(e.objects) for e in current.values())
    assert progress.late_revisions == sum(r.late for r in ledger.revisions)
    order = {(p.actor_a, p.actor_b): p for p in baseline.order.pairs}
    links = {(p.actor_a, p.actor_b): len(p.evidence) for p in baseline.candidates.pairs}
    for a, b in combinations(baseline.candidates.actors, 2):
        info = ledger.pair_support(b, a, max_access=HIGH)
        pair = order.get((a, b))
        expected = (pair.support - pair.x, pair.x, pair.n_ties) if pair else (0, 0, 0)
        assert (info.a_first, info.b_first, info.ties) == expected
        assert info.object_matches == links.get((a, b), 0)
        assert info.revision == progress.revision
        assert (
            info.namespace == progress.namespace
            and info.access_tier == progress.access_tier
        )
    return snapshot


@pytest.mark.parametrize("seed,window", [(73, 0), (97, 0.5), (191, 5)])
def test_per_operation_differential(seed, window):
    rng = random.Random(seed)
    parameters = dict(window_seconds=window, min_support=1, seed=seed)
    ledger = EventLedger(**parameters)
    ledger.advance_watermark(START)
    current = {}
    compare(ledger, current, parameters)
    for i in range(55):
        key = f"id-{i}" if i < 6 or rng.random() < 0.34 else rng.choice(tuple(current))
        kind = rng.choice(("event", "event", "event", "inferred", "batch", "unknown"))
        offset = (
            rng.choice((-500, 0, 0, 500, 1000, 2000)) if kind != "unknown" else None
        )
        tier = current[key].access_tier if key in current else AccessTier.PUBLIC
        if i == 21:
            tier = HIGH
        event = sample(
            key,
            rng.choice("abcd"),
            offset,
            rng.choice(("x", "y", "y", "z", None)),
            rng.sample(("a", "b", "common"), rng.randrange(4)),
            kind,
            rng.choice((0, 500, 1000)),
            tier,
        )
        if key in current:
            assert ledger.revise(event, reason="synthetic correction") == (
                event != current[key]
            )
        else:
            assert ledger.add(event)
        current[key] = event
        progress = ledger.progress(max_access=HIGH)
        assert not ledger.add(event)
        assert ledger.progress(max_access=HIGH) == progress
        compare(ledger, current, parameters)


def test_earliest_removal_changes_precision_tie_order_and_prevalence():
    params = dict(window_seconds=0.5)
    ledger = EventLedger(**params)
    current = {}
    for event in (
        sample("a-late", "a", 1000),
        sample("a-early", "a", 0, precision=1000),
        sample("b", "b", 500),
        sample("other", "c", None, None, ("x", "y"), "unknown"),
    ):
        ledger.add(event)
        current[event.event_id] = event
    original = compare(ledger, current, params)
    assert ledger.pair_support("a", "b").ties == 1
    assert ledger.pair_support("a", "b").object_matches == 2
    assert original.order.duplicate_count == 1
    assert original.candidates.pairs[0].rarity_score == 0
    for event in (
        sample("a-early", "a", None, "run", (), "batch"),
        sample("other", "c", None, None, ("y",), "unknown"),
    ):
        ledger.revise(event, reason="clock unavailable")
        current[event.event_id] = event
        changed = compare(ledger, current, params)
    assert ledger.pair_support("a", "b").b_first == 1
    assert ledger.pair_support("a", "b").object_matches == 1
    assert changed.order.duplicate_count == 0
    assert changed.candidates.pairs[0].rarity_score > 0
    assert original.order.duplicate_count == 1
    assert original.candidates.pairs[0].rarity_score == 0


def test_locality_no_batch_calls_and_access_upgrade_on_unrelated_pair(monkeypatch):
    ledger = EventLedger(max_update_work=12)
    for i in range(25):
        ledger.add(
            sample(str(i), f"idle-{i}", episode=f"alone-{i}", objects=(f"sku-{i}",))
        )
    for actor, segment in (("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")):
        ledger.add(sample(actor, actor, episode=segment, objects=(segment,)))
    ledger.snapshot()
    calls = []
    fit = _incremental._analyze

    def record(panel, pair, *args):
        calls.append(pair)
        return fit(panel, pair, *args)

    def forbid(*args, **kwargs):
        pytest.fail("a batch operation ran during incremental update or snapshot")

    for name in ("analyze_events", "discover_candidates", "order_run"):
        monkeypatch.setattr(pipeline, name, forbid)
    monkeypatch.setattr(_incremental, "_analyze", record)
    ledger.revise(sample("a", "a", 700, "x", ("x",)), reason="late action")
    progress = ledger.progress()
    assert progress.last_order_pairs == progress.last_candidate_pairs == 1
    assert progress.last_work < progress.events
    assert ledger.pair_support("a", "b").b_first == 1
    assert calls == []
    ledger.snapshot()
    ledger.snapshot()
    assert calls == [("a", "b")]

    ledger.add(sample("gap", "z", None, None, (), "unknown", tier=HIGH))
    bundle = ledger.snapshot()
    assert calls == [("a", "b")]
    for pair in bundle.order.pairs:
        assert "missing_episode" in pair.warnings
        assert pair.access_tier == HIGH and all(
            item.access_tier == HIGH for item in pair.evidence
        )
    assert bundle.candidates.access_tier == HIGH
    for read in (
        ledger.progress,
        lambda: ledger.pair_support("a", "b"),
        bundle.manifest,
    ):
        with pytest.raises(ContractError, match="export_access_denied"):
            read()
    assert ledger.progress(max_access=HIGH).access_tier == HIGH
    assert ledger.pair_support("a", "b", max_access=HIGH).access_tier == HIGH


@pytest.mark.parametrize(
    "options, code",
    [
        ({"max_object_links": 2}, "object_link_limit"),
        ({"max_update_work": 3}, "update_work_limit"),
        ({"max_comparisons": 1}, "candidate_comparison_limit"),
    ],
)
def test_failed_add_retains_last_accepted_index(options, code):
    ledger = EventLedger(**options)
    ledger.add(sample("a", "a", episode=None))
    ledger.add(sample("b", "b", episode=None))
    before = ledger.revisions, ledger.progress(), ledger.snapshot()
    with pytest.raises(InputLimitError, match=code):
        ledger.add(sample("c", "c", episode="late", tier=HIGH))
    assert before == (ledger.revisions, ledger.progress(), ledger.snapshot())


def test_failed_revision_rolls_back_both_indexes_and_taint(monkeypatch):
    ledger = EventLedger(max_comparisons=1)
    for key, ep in (("a", "x"), ("b", "x"), ("c", "y")):
        ledger.add(sample(key, key, episode=ep, objects=()))
    before = ledger.revisions, ledger.progress(), ledger.snapshot()
    with pytest.raises(InputLimitError, match="order_comparison_limit"):
        ledger.revise(sample("c", "c", episode="x", tier=HIGH), reason="new episode")
    assert before == (ledger.revisions, ledger.progress(), ledger.snapshot())

    def fault(*args):
        raise RuntimeError("staged comparison failure")

    with monkeypatch.context() as patch:
        patch.setattr(_incremental, "_ordering", fault)
        with pytest.raises(RuntimeError):
            ledger.revise(
                sample("a", "a", 10, episode="x", tier=HIGH), reason="new receipt"
            )
    assert before == (ledger.revisions, ledger.progress(), ledger.snapshot())
    ledger.advance_watermark(START)
    ledger.seal()
    assert ledger.progress().state == ledger.pair_support("a", "b").state == "final"
    assert ledger.snapshot() == before[2]
    with pytest.raises(ContractError, match="ledger_is_sealed"):
        ledger.revise(sample("a", "a"), reason="too late")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_comparisons": False},
        {"min_support": 0},
        {"seed": True},
        {"window_seconds": float("nan")},
        {"window_seconds": -1},
        {"max_update_work": 0},
        {"max_object_links": True},
    ],
)
def test_invalid_configuration_rejected_before_first_write(kwargs):
    with pytest.raises(ContractError):
        EventLedger(**kwargs)


def test_receipt_revision_skips_both_joins_and_preserves_future_retraction(monkeypatch):
    ledger = EventLedger()
    current = {actor: sample(actor, actor) for actor in ("a", "b", "c")}
    for event in current.values():
        ledger.add(event)
    ledger.snapshot()

    def forbid(*args):
        pytest.fail("receipt-only revision repeated a join")

    with monkeypatch.context() as patch:
        patch.setattr(_incremental.EventIndex, "_incident", forbid)
        patch.setattr(_incremental, "_ordering", forbid)
        patch.setattr(_incremental, "_analyze", forbid)
        current["a"] = sample("a", "a", tier=HIGH)
        ledger.revise(current["a"], reason="access corrected")
        assert ledger.progress(max_access=HIGH).last_order_pairs == 0
        assert ledger.progress(max_access=HIGH).last_candidate_pairs == 0
        compare(ledger, current, {})
    current["a"] = sample("a", "d", 800, "other", ("new",), tier=HIGH)
    ledger.revise(current["a"], reason="new route")
    compare(ledger, current, {})


def test_attribute_type_change_is_a_revision_even_when_python_values_compare_equal():
    from dataclasses import replace

    ledger = EventLedger()
    original = replace(sample("one", "a"), attributes={"v": 1})
    ledger.add(original)
    changed = replace(original, attributes={"v": True})
    assert ledger.revise(changed, reason="correct type")
    assert ledger.revisions[-1].old_hash != ledger.revisions[-1].new_hash
    assert not ledger.revise(changed, reason="unchanged")
