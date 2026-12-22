"""First-event order when multiple observed episodes represent the same unit."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Optional

from coactivity._reference import PairTestRecord, _field
from coactivity.core.stats_utils import validate_fdr_method, validate_integer
from coactivity.order import (
    OrderEvidence,
    _adjust,
    _analyze,
    _pair_details,
    _pair_evidence,
    _prepare,
)
from coactivity.schema import AccessTier, ContractError, Record, _label


@dataclass(frozen=True)
class UnitEvidence(Record):
    unit_id: str
    decision: str
    observations: tuple[OrderEvidence, ...]


@dataclass(frozen=True)
class ReplicateOrderResult(PairTestRecord):
    actor_a: str
    actor_b: str
    observed_episodes: int
    support: int
    x: int
    consistency: Optional[float]
    expected_null: Optional[float]
    pvalue: Optional[float]
    qvalue: Optional[float]
    status: str
    evidence: tuple[UnitEvidence, ...]
    warnings: tuple[str, ...]
    family_size: int
    fdr_method: str
    min_support: int
    namespace: str
    access_tier: AccessTier
    null: str = "independent_fair_unit_order"

    def __post_init__(self):
        self._record_test(
            feature="first_event_order_by_unit",
            parameters=dict(
                method="exact_two_sided_binomial",
                n=self.support,
                x=self.x,
                probability_a_first=0.5,
                min_support=self.min_support,
                rule="unanimous_untied_shared_episodes",
                family="all_pairs_reaching_unit_minimum",
            ),
            preserves=(
                "observed_pair_membership",
                "declared_partition",
                "eligible_units",
            ),
            assumptions=(
                "units_fixed_before_order_inspection",
                "independent_fair_unit_signs_given_eligibility",
            ),
        )


@dataclass(frozen=True)
class ReplicateOrderRun(Record):
    pairs: tuple[ReplicateOrderResult, ...]
    assignments: tuple[tuple[str, str], ...]
    n_events: int
    n_missing_episode: int
    n_unusable_time: int
    duplicate_count: int
    family_size: int
    warnings: tuple[str, ...]
    namespace: str
    access_tier: AccessTier


def _vote(unit_id, observations):
    signs = {item.ordering for item in observations}
    if {"a_first", "b_first"} <= signs:
        decision = "conflict"
    elif "tie" in signs:
        decision = "unresolved"
    else:
        decision = observations[0].ordering
    return UnitEvidence(unit_id, decision, tuple(observations))


def _evaluate(panel, actors, observations, units, minimum, method):
    grouped = defaultdict(list)
    for item in observations:
        grouped[units[item.episode_id]].append(item)
    groups = tuple(_vote(key, grouped[key]) for key in sorted(grouped))
    # Every retained observation within the unit has exactly the same sign.
    votes = [g.observations[0] for g in groups if g.decision in ("a_first", "b_first")]
    summary = _analyze(panel, actors, votes, minimum, method)
    warnings = _pair_details(panel, actors, observations)[-1]
    warnings.update(summary.warnings)
    if len(groups) < len(observations):
        warnings.add("shared_unit")
    if any(g.decision == "conflict" for g in groups):
        warnings.add("conflicting_unit_order")
    if any(g.decision == "unresolved" for g in groups):
        warnings.add("unresolved_unit_order")
    if "single_untied_episode" in warnings:
        warnings.remove("single_untied_episode")
        warnings.add("single_eligible_unit")
    return ReplicateOrderResult(
        actor_a=actors[0],
        actor_b=actors[1],
        observed_episodes=len(observations),
        support=summary.support,
        x=summary.x,
        consistency=summary.consistency,
        expected_null=summary.expected_null,
        pvalue=summary.pvalue,
        qvalue=None,
        status=summary.status if votes else "no_eligible_units",
        evidence=groups,
        warnings=tuple(sorted(warnings)),
        family_size=0,
        fdr_method=method,
        min_support=minimum,
        namespace=panel.namespace,
        access_tier=panel.access_tier,
    )


def replicate_order_run(
    events: Iterable,
    *,
    episode_units: Mapping[str, str],
    min_support: int = 2,
    fdr_method: str = "by",
    max_comparisons: int = 500_000,
) -> ReplicateOrderRun:
    """Count one sign per predeclared unit with unanimous usable pair orders.

    Supply a total partition of the labeled episodes, including unusable ones.
    Independent, fair unit signs conditional on eligibility are an assumption.
    No equivalence or independence is inferred from the data.
    """
    minimum = validate_integer(min_support, "min_support", minimum=1)
    method = validate_fdr_method(fdr_method)
    if not isinstance(episode_units, Mapping):
        raise ContractError("invalid_episode_units")
    units = {
        _label(key, "episode_id"): _label(value, "unit_id")
        for key, value in episode_units.items()
    }
    seen = set()

    def checked():
        for event in events:
            episode = _field(event, "episode_id")
            if episode is not None:
                seen.add(_label(episode, "episode_id"))
            yield event

    panel = _prepare(checked())
    if seen != units.keys():
        raise ContractError("episode_unit_coverage_mismatch")
    observations = _pair_evidence(panel, max_comparisons)
    pairs, family = _adjust(
        [
            _evaluate(panel, key, observations[key], units, minimum, method)
            for key in sorted(observations)
        ],
        method,
    )
    return ReplicateOrderRun(
        pairs,
        tuple(sorted(units.items())),
        panel.n_events,
        panel.n_missing_episode,
        panel.n_unusable_time,
        sum(panel.repeats.values()),
        family,
        panel.warnings,
        panel.namespace,
        panel.access_tier,
    )
