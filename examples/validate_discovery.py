"""Deterministic retail retrieval exercise. Run python -m examples.validate_discovery."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from itertools import combinations
import json

from coactivity.candidates import discover_candidates
from coactivity.groups import candidate_groups
from coactivity.ingest import normalize_events

WINDOW, BUDGET, RECALL_TARGET = 30, 10, 0.99
TERMINALS = tuple(f"t{i:02}" for i in range(24))
TEAM = ("t03", "t08", "t12", "t17", "t22")
CHANGED = ("t03", "t08", "t12", "t19", "t20")
PERIODS = 6


def panel(
    members=TEAM,
    *,
    start=0,
    cadence=7,
    copies=False,
    missing=False,
    flash=True,
    coverage_gap=False,
):
    """Generate six externally defined sales days, with one scan per event ID."""
    rows = []
    origin = datetime(2032, 1, 1, 8, tzinfo=timezone.utc)
    for i in range(PERIODS):
        day = start + cadence * i
        base = origin + timedelta(days=day)

        def add(actor, product, segment, seconds, lost=False):
            when = base + timedelta(seconds=seconds)
            rows.append(
                {
                    "actor_id": actor,
                    "event_id": f"{day}-{actor}-{product}",
                    "object_id": product,
                    "episode_id": f"{day}-{segment}",
                    "event_time": None if lost else when,
                    "observed_time": base + timedelta(hours=4),
                    "namespace": "synthetic-retail",
                }
            )

        for actor in TERMINALS:
            # Retain every terminal in the universe even if opening scans are lost.
            add(actor, f"stock-{actor}", "inventory", 0)
            if not (coverage_gap and actor == TERMINALS[-1]):
                add(actor, "opening", "open", 60)
        for j, actor in enumerate(members):
            add(
                actor,
                f"offer-{day}",
                "sale",
                600 + (0, 7, 15, 23, 30)[j],
                lost=missing and j == 4,
            )
            if copies:
                rows.append(rows[-1].copy())
        if flash and i == 0:
            # Eight different products, but one simultaneous clearance episode.
            for actor in TERMINALS[:3]:
                for k in range(8):
                    add(actor, f"clearance-{k}", "flash", 1200 + k)
    return rows


def discover(rows):
    batch = normalize_events(rows)
    if batch.rejected:
        raise ValueError("Unexpected rejected fixture rows")
    run = discover_candidates(batch.events, window_seconds=WINDOW)
    return run, len(batch.duplicates)


def recurring_support(run):
    users = dict(run.object_actor_prevalence)
    return {
        (p.actor_a, p.actor_b): len(
            {
                e.episode_id
                for e in p.evidence
                if e.episode_id is not None and users[e.object_id] < len(run.actors)
            }
        )
        for p in run.pairs
    }


def nominate(run):
    """Freeze pair rankings and one group without access to planted labels."""
    pairs = {(p.actor_a, p.actor_b): p for p in run.pairs}
    support = recurring_support(run)
    scores = {
        "matches": {key: len(p.evidence) for key, p in pairs.items()},
        "rarity": {key: p.rarity_score for key, p in pairs.items()},
        "repeat": {key: n for key, n in support.items() if n >= 2},
    }
    reviewed = {}
    for method, values in scores.items():
        keys = sorted(
            (k for k, score in values.items() if score > 0),
            key=lambda k: (-values[k], k),
        )
        reviewed[method] = tuple(keys[:BUDGET])

    # Score actual component/ego proposals. Repeated edges only. Never pick by truth.
    proposals = {}
    for group in candidate_groups(run):
        edges = combinations(sorted(group.actors), 2)
        total = sum(scores["repeat"].get(edge, 0) for edge in edges)
        if total:
            proposals[group.actors] = total
    best = min(proposals, key=lambda g: (-proposals[g], g), default=())
    return reviewed, best


def evaluate(run, members, nominations):
    """Evaluate frozen predictions against labels, and separately audit the join."""
    truth = set(combinations(sorted(members), 2))
    # Shared opening evidence alone cannot count as a recovered campaign.
    detected = {
        (p.actor_a, p.actor_b)
        for p in run.pairs
        if any(e.object_id.startswith("offer-") for e in p.evidence)
    }
    retrieved = len(truth & detected)
    support = recurring_support(run)
    reviewed, group = nominations
    rankings = {}
    for method, keys in reviewed.items():
        hits = len(truth.intersection(keys))
        rankings[method] = {
            "returned": len(keys),
            "true_pairs": hits,
            "precision_at_k": hits / BUDGET,
            "recurring_in_period": sum(support.get(key, 0) >= 2 for key in keys),
        }
    intersection = len(set(group).intersection(members))
    union = len(set(group).union(members))
    return {
        "all_candidate_pairs": len(run.pairs),
        "excluded_times": run.excluded_time_count,
        "planted_pairs": len(truth),
        "retrieved_planted": retrieved,
        "candidate_recall": retrieved / len(truth) if truth else None,
        "rankings": rankings,
        "group": {
            "size": len(group),
            "jaccard": intersection / union if union else None,
            "f1": 2 * intersection / (len(group) + len(members)) if union else None,
        },
    }


def validate():
    train, _ = discover(panel())
    frozen = nominate(train)
    discovery = evaluate(train, TEAM, frozen)
    audits = {}
    for label, members, options in (
        ("duplicates", TEAM, {"copies": True}),
        ("missing_times", TEAM, {"missing": True}),
        ("schedule", (), {"flash": False}),
        ("one_off", (), {}),
        ("schedule_gap", (), {"flash": False, "coverage_gap": True}),
    ):
        run, duplicate_ids = discover(panel(members, **options))
        audits[label] = {
            **evaluate(run, members, nominate(run)),
            "duplicate_ids": duplicate_ids,
        }

    future = {}
    # Three alternative futures. No ranking, threshold fitting or group search here.
    for label, members, cadence in (
        ("stable", TEAM, 7),
        ("nine_days", TEAM, 9),
        ("changed_members", CHANGED, 7),
    ):
        run, _ = discover(panel(members, start=42, cadence=cadence))
        future[label] = evaluate(run, members, frozen)
    return {
        "window_seconds": WINDOW,
        "review_budget": BUDGET,
        "complete_recall_target": RECALL_TARGET,
        "complete_recall_pass": discovery["candidate_recall"] >= RECALL_TARGET,
        "discovery": discovery,
        "stress": audits,
        "held_out": future,
    }


if __name__ == "__main__":
    print(json.dumps(validate(), allow_nan=False, indent=2, sort_keys=True))
