"""Raw statistics must keep event scope through filters, replay and detachment."""

from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
import json

import pytest

from coactivity.interchange import _check_access
from coactivity.latency import conditional_latency_run
from coactivity.margins import margin_run
from coactivity.order import order_consistency, order_run
from coactivity.recurrence import group_recurrence
from coactivity.schema import AccessTier, ContractError, Event, TimeQuality

STARTS = {str(day): datetime(2031, 1, day, tzinfo=timezone.utc) for day in (1, 2)}
HIGH = AccessTier.AUTHORIZED_FIRST_PARTY


def _rows():
    return [
        Event(
            f"{episode}-{actor}",
            actor,
            start + timedelta(seconds=offset),
            start + timedelta(minutes=1),
            "scan",
            namespace="synthetic",
            episode_id=episode,
            object_id=episode,
            time_quality=TimeQuality("event"),
        )
        for episode, start in STARTS.items()
        for actor, offset in (("a", 1), ("b", 2))
    ]


@pytest.fixture(params=("order", "latency", "margins", "recurrence"))
def run(request):
    def invoke(events):
        if request.param == "order":
            return order_run(iter(events))
        if request.param == "latency":
            return conditional_latency_run(iter(events), STARTS)
        if request.param == "margins":
            return margin_run(iter(events))
        return group_recurrence(iter(events), [("a", "b")], design="prespecified")

    return invoke


def _records(result):
    yield result
    for item in getattr(result, "pairs", getattr(result, "groups", ())):
        yield item
        yield from item.evidence


def _assert_scope(result, namespace, tier):
    for record in _records(result):
        assert record.namespace == namespace
        assert record.access_tier is tier
        detached = json.loads(json.dumps(record.to_dict(), allow_nan=False))
        assert detached["namespace"] == namespace
        assert detached["access_tier"] == tier.value
        _check_access(record, tier)
        if tier != AccessTier.PUBLIC:
            with pytest.raises(ContractError, match="export_access_denied"):
                _check_access(record, AccessTier.PUBLIC)


@pytest.mark.parametrize("tier", [AccessTier.ENRICHED_PUBLIC, HIGH])
def test_excluded_or_duplicate_record_preserves_strictest_scope(run, tier):
    public = _rows()
    restricted = replace(public[0], access_tier=tier)
    discarded = replace(
        restricted,
        event_id="gap",
        episode_id=None,
        object_id=None,
        event_time=None,
        time_quality=TimeQuality("unknown"),
    )
    for extra in (restricted, discarded, replace(discarded, episode_id="1")):
        rows = public + [extra]
        result = run(rows)
        _assert_scope(result, "synthetic", tier)
        assert len(list(_records(result))) >= 3
        assert result == run(e.to_dict() for e in reversed(rows))
        # The access label cannot change the statistics or which evidence won.
        low = run(public + [replace(extra, access_tier=AccessTier.PUBLIC)])
        _, observed, *evidence = _records(result)
        _, expected, *public_evidence = _records(low)
        assert [
            replace(e, access_tier=AccessTier.PUBLIC) for e in evidence
        ] == public_evidence
        assert (
            replace(
                observed, access_tier=AccessTier.PUBLIC, evidence=tuple(public_evidence)
            )
            == expected
        )
    _assert_scope(run([discarded]), "synthetic", tier)


def test_mixed_tiers_replay_and_legacy_tuple(run):
    rows = _rows()
    rows[0] = replace(rows[0], access_tier=AccessTier.ENRICHED_PUBLIC)
    rows[1] = replace(rows[1], access_tier=HIGH)
    _assert_scope(run(rows), "synthetic", HIGH)
    (pair,) = order_consistency(rows)
    assert pair.namespace == "synthetic" and pair.access_tier is HIGH
    assert all(e.access_tier is HIGH for e in pair.evidence)


def test_local_public_defaults_and_prior_positional_arguments(run):
    rows = [e.to_dict() for e in _rows()]
    for row in rows:
        del row["namespace"], row["access_tier"]
    result = run(rows)
    _assert_scope(result, "local", AccessTier.PUBLIC)
    _assert_scope(run([]), "local", AccessTier.PUBLIC)
    for record in _records(result):
        original = [
            getattr(record, f.name)
            for f in fields(record)
            if f.init and f.name not in {"namespace", "access_tier"}
        ]
        assert type(record)(*original) == record


def test_reserved_namespace_requires_authorized_tier_per_row(run):
    rows = [
        dict(e.to_dict(), namespace="first_party", access_tier=HIGH.value)
        for e in _rows()
    ]
    _assert_scope(run(rows), "first_party", HIGH)
    for bad in (None, "public", "enriched_public"):
        last = dict(rows[-1], episode_id=None, event_time=None, object_id=None)
        if bad is None:
            del last["access_tier"]
        else:
            last["access_tier"] = bad
        with pytest.raises(
            ContractError, match="first_party_namespace_requires_authorized_access"
        ):
            run(rows[:-1] + [last])


def test_reject_invalid_tiers_and_mixed_namespace_on_filtered_rows(run):
    rows = _rows()
    gap = dict(
        rows[0].to_dict(),
        event_id="gap",
        episode_id=None,
        event_time=None,
        object_id=None,
        time_quality={"kind": "unknown"},
    )
    for invalid in (None, "", "restricted", 0, [], {}):
        with pytest.raises(ContractError, match="invalid_access_tier"):
            run(rows + [dict(gap, access_tier=invalid)])
    with pytest.raises(ContractError, match="one_namespace_layer_and_source"):
        run(rows + [dict(gap, namespace="different")])
