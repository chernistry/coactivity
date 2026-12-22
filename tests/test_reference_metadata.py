"""Reference models must survive standalone and nested JSON serialization."""

from datetime import datetime, timedelta, timezone
import json

import pytest

from coactivity.latency import conditional_latency_run
from coactivity.margins import margin_run
from coactivity.order import order_run
from coactivity.recurrence import group_recurrence
from coactivity.schema import EvidenceResult, Support


@pytest.mark.parametrize("limit", [0, 40320])
def test_reference_receipts_remain_valid_when_detached(limit):
    starts = {str(i): datetime(2026, 1, i + 1, tzinfo=timezone.utc) for i in range(3)}
    rows = [
        dict(
            event_id=f"{i}-{actor}",
            episode_id=i,
            actor_id=actor,
            object_id=i,
            event_time=clock + timedelta(seconds=delay),
            time_quality={"kind": "event"},
        )
        for i, clock in starts.items()
        for actor, delay in (("a", 1), ("b", 2))
    ]
    settings = dict(exact_limit=limit, random_state=23, permutations=19)
    runs = [
        order_run(rows),
        conditional_latency_run(rows, starts, **settings),
        margin_run(rows, **settings),
        group_recurrence(
            rows, [("a", "b")], design="holdout", held_out_partition="later", **settings
        ),
    ]
    for i, run in enumerate(runs):
        key = "groups" if i == 3 else "pairs"
        (record,) = getattr(run, key)
        detached = json.loads(json.dumps(run.to_dict(), allow_nan=False))[key][0]
        assert detached == record.to_dict()
        model = detached["null_model"]
        assert model["assumptions"] and model["preserves"]
        params = model["parameters"]
        assert "family" in params
        search = detached["search_context"]
        assert search["correction"] == "by" and search["candidates_tested"] == 1
        if i == 3:
            assert search["discovery_or_confirmation"] == "confirmation"
            assert search["held_out_partition"] == "later"
        else:
            assert search["discovery_or_confirmation"] == "discovery"
        if i and not limit:
            assert params["draws"] == 19 and params["deterministic_seed"] == 23
            assert record.pvalue == (params["exceedances"] + 1) / 20
        else:
            assert "draws" not in params
            if i:
                assert (
                    record.pvalue == params["exceedances"] / params["enumeration_size"]
                )
        wrapped = EvidenceResult(
            result_id="r",
            candidate_id="pair",
            capability_id="example",
            claim_ceiling="alignment",
            support=Support(actors=2),
            null_model=record.null_model,
            search_context=record.search_context,
            created_at=starts["0"],
            software_version="test",
            p_value=record.pvalue,
            q_value=record.qvalue,
            deterministic_seed=params.get("deterministic_seed"),
        )
        assert EvidenceResult.from_dict(wrapped.to_dict()) == wrapped
