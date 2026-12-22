from itertools import combinations
import random

import pytest

from coactivity.candidates import discover_candidates, rare_object_scores, window_sensitivity
from coactivity.ingest import InputLimitError, normalize_events


def events():
    rows = [dict(event_id=f"{actor}-{obj}", actor_id=actor, object_id=obj,
                 episode_id=obj, event_time=f"2031-01-0{day}T10:00:0{offset}Z",
                 observed_time="2031-01-05T00:00:00Z")
            for day, obj in enumerate(("common", "uncommon"), 1)
            for offset, actor in enumerate(("a", "b", "c", "d") if day == 1 else ("a", "b"))]
    return normalize_events(rows).events


def test_sparse_join_matches_brute_force_oracle():
    data = events()
    for window in (0, 1, 3, 300):
        expected = set()
        for a, b in combinations(data, 2):
            if a.actor_id == b.actor_id:
                continue
            if abs((a.event_time-b.event_time).total_seconds()) <= window:
                for obj in set(a.objects) & set(b.objects):
                    expected.add((tuple(sorted((a.event_id, b.event_id))), obj))
        run = discover_candidates(data, window_seconds=window)
        actual = {(tuple(sorted((item.event_a_id, item.event_b_id))), item.object_id) for pair in run.pairs for item in pair.evidence}
        assert actual == expected
    shuffled = list(data)
    random.Random(1).shuffle(shuffled)
    assert discover_candidates(shuffled) == discover_candidates(data)


def test_common_template_has_zero_rarity():
    score = rare_object_scores(events())
    assert score["common"] == 0 and score["uncommon"] > 0
    run = discover_candidates(events())
    ab = next(pair for pair in run.pairs if (pair.actor_a, pair.actor_b) == ("a", "b"))
    assert ab.episode_count == 2 and ab.object_count == 2
    assert set(ab.event_ids) == {"a-common", "b-common", "a-uncommon", "b-uncommon"}
    assert "discovery_only" in run.warnings


def test_restoring_event_time_removes_import_burst():
    rows = [dict(event_id=f"e{i}", actor_id=str(i), object_id="object",
                 event_time=None, observed_time="2031-01-01T00:00:00Z", time_quality={"kind": "batch"}) for i in range(4)]
    run = discover_candidates(normalize_events(rows).events)
    assert not run.pairs and run.excluded_time_count == 4
    for i, row in enumerate(rows):
        row["event_time"] = f"2031-01-01T0{i*2}:00:00Z"
        row["time_quality"] = {"kind": "event"}
    assert not discover_candidates(normalize_events(rows).events).pairs


def test_window_sweep_and_limits_are_explicit():
    runs = window_sensitivity(events(), windows=(0, 3))
    assert len(runs[0].pairs) == 0 and len(runs[1].pairs) == 6
    with pytest.raises(InputLimitError):
        discover_candidates(events(), max_candidates=1)
    with pytest.raises(InputLimitError):
        discover_candidates(events(), max_comparisons=1)
