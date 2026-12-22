from dataclasses import replace

import pytest

from coactivity.candidates import discover_candidates
from coactivity.cli import demo_rows
from coactivity.experimental import group_evolution, role_summary, sequence_motifs, source_concentration
from coactivity.groups import candidate_groups
from coactivity.ingest import normalize_events
from coactivity.schema import ContractError


def test_popular_object_is_not_a_dense_group_signal():
    rows = [dict(event_id=f"e{i}", actor_id=f"s{i}", object_id="popular",
                 event_time=f"2031-01-01T00:00:0{i}Z", observed_time="2031-01-02T00:00:00Z") for i in range(4)]
    assert not candidate_groups(discover_candidates(normalize_events(rows).events))
    rows += [dict(event_id=f"planted{i}", actor_id=f"s{i}", object_id="rare",
                  event_time=f"2031-01-02T00:00:0{i}Z", observed_time="2031-01-03T00:00:00Z") for i in range(3)]
    groups = candidate_groups(discover_candidates(normalize_events(rows).events))
    assert len(groups) == 1 and groups[0].actors == ("s0", "s1", "s2")
    assert groups[0].density == 1
    assert "candidate_only" in groups[0].warnings
    assert len(groups[0].event_ids) == 6


def test_exact_split_merge_oracle():
    periods = {"before": [("a", "b", "c", "d")], "split": [("a", "b"), ("c", "d")], "merged": [("a", "b", "c", "d")]}
    transitions = group_evolution(periods)
    assert [edge.kind for edge in transitions] == ["split", "split", "merge", "merge"]
    assert all(edge.jaccard == 0.5 for edge in transitions)
    with pytest.raises(ContractError):
        group_evolution(periods, max_comparisons=1)


def test_role_support_missing_actor_and_precision():
    events = normalize_events(demo_rows()).events
    roles = role_summary(events)
    assert roles[0].actor_id == "dispatch" and roles[0].first_credit == 3
    assert roles[1].last_credit == 3
    assert not role_summary([event for event in events if event.actor_id == "queue"])
    rounded = [replace(event, time_quality={"kind": "event", "precision_ms": 300_000}) for event in events]
    roles = role_summary(rounded)
    assert roles[0].first_credit == roles[1].first_credit == 1.5
    assert "finite_time_precision" in roles[0].warnings


def test_motifs_are_templates_not_probability_estimates():
    rows = demo_rows()
    for row in rows:
        row["event_type"] = "dispatch" if row["actor_id"] == "dispatch" else "acknowledge"
    events = normalize_events(rows).events
    motif, = sequence_motifs(events)
    assert motif.event_types == ("dispatch", "acknowledge") and len(motif.episode_ids) == 3
    assert "selection_adjusted_significance_unavailable" in motif.warnings
    assert source_concentration(events)["herfindahl"] == 1
    for row in rows:
        row["event_time"] = row["event_time"].replace("10:04", "10:00")
    assert not sequence_motifs(normalize_events(rows).events)
