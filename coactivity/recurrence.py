"""Recurrence of declared groups under fixed simple incidence margins."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import permutations as arrangements
from typing import Optional

import numpy as np

from coactivity._reference import (
    InputScope,
    _field,
    _key,
    check_work,
    exact_size,
    reference_budget,
    bounded_integer,
    sampling_parameters,
)
from coactivity.core.stats_utils import validate_fdr_method, validate_integer
from coactivity.order import _adjust
from coactivity.schema import (
    AccessTier,
    ContractError,
    NullModel,
    Record,
    SearchContext,
)


@dataclass(frozen=True)
class GroupEpisode(Record):
    episode_id: str
    # One lexically first representative event per actor in group order.
    event_ids: tuple[str, ...]
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC


@dataclass(frozen=True)
class RecurrenceResult(Record):
    actors: tuple[str, ...]
    support: int
    statistic: int
    evidence: tuple[GroupEpisode, ...]
    status: str
    warnings: tuple[str, ...]
    expected_null: Optional[float] = None
    pvalue: Optional[float] = None
    qvalue: Optional[float] = None
    family_size: int = 0
    exceedances: Optional[int] = None
    null_model: Optional[NullModel] = None
    search_context: Optional[SearchContext] = None
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC

    @property
    def event_ids(self) -> tuple[str, ...]:
        return tuple(key for e in self.evidence for key in e.event_ids)


@dataclass(frozen=True)
class RecurrenceRun(Record):
    groups: tuple[RecurrenceResult, ...]
    design: str
    held_out_partition: Optional[str]
    min_support: int
    actor_totals: tuple[tuple[str, int], ...]
    episode_sizes: tuple[tuple[str, int], ...]
    n_events: int
    n_missing_episode: int
    duplicate_count: int
    null: str
    method: str
    fdr_method: str
    family_size: int
    attempts: int
    accepted: int
    requested_draws: int
    random_state: Optional[int]
    warnings: tuple[str, ...]
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC


def _group(values):
    if isinstance(values, (str, bytes)):
        raise ContractError("expected_actor_group")
    actors = tuple(sorted(_key({"actor": item}, "actor") for item in values))
    if len(set(actors)) != len(actors) or len(actors) < 2:
        raise ContractError("group_requires_distinct_actors")
    return actors


def _membership(events):
    scope = InputScope("recurrence_requires_one_namespace_layer_and_source")
    seen, episodes = {}, defaultdict(dict)
    count = missing = repeats = 0
    totals = defaultdict(int)
    for event in events:
        scope.include(event)
        count += 1
        actor, key = _key(event, "actor_id"), _key(event, "event_id")
        episode = _field(event, "episode_id")
        if episode is not None:
            episode = _key(event, "episode_id")
        if seen.setdefault(key, (actor, episode)) != (actor, episode):
            raise ContractError("ambiguous_event_id")
        if episode is None:
            missing += 1
            continue
        if actor in episodes[episode]:
            repeats += 1
            episodes[episode][actor] = min(episodes[episode][actor], key)
        else:
            episodes[episode][actor] = key
            totals[actor] += 1
    return (
        dict(sorted(episodes.items())),
        tuple(sorted(totals.items())),
        count,
        missing,
        repeats,
        scope,
    )


def _simple(assignment, sizes):
    """Accept iff no actor fills two labeled slots of the same episode."""
    cursor, episodes = 0, []
    for size in sizes:
        members = set(assignment[cursor : cursor + size])
        if len(members) != size:
            return None
        episodes.append(members)
        cursor += size
    return episodes


def _reference(totals, sizes, groups, observed, minimum, budget, exact, seed, cap):
    index = {actor: i for i, (actor, _) in enumerate(totals)}
    labels = tuple(i for i, (_, n) in enumerate(totals) for _ in range(n))
    targets = [set(index.get(actor, -1) for actor in group) for group in groups]
    if exact:
        stream = arrangements(labels)
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        slots = np.array(labels, dtype=np.int64)
        stream = (rng.permutation(slots) for _ in range(cap))
    hits = [0] * len(groups)
    sums = [0] * len(groups)
    accepted = attempts = 0
    for assignment in stream:
        attempts += 1
        table = _simple(assignment, sizes)
        if table is None:
            continue
        accepted += 1
        for i, target in enumerate(targets):
            count = sum(target <= participants for participants in table)
            score = count if count >= minimum else 0
            sums[i] += count
            hits[i] += int(score >= observed[i].statistic)
        if not exact and accepted == budget:
            break
    method = "exact" if exact else "monte_carlo"
    if not exact and accepted < budget:
        return "exhausted", attempts, accepted, observed
    add = int(not exact)
    results = [
        replace(
            result,
            expected_null=total / accepted,
            exceedances=hit,
            pvalue=(hit + add) / (accepted + add),
        )
        for result, hit, total in zip(observed, hits, sums)
    ]
    return method, attempts, accepted, results


def group_recurrence(
    events: Iterable,
    groups: Iterable[Iterable[str]],
    *,
    design: str = "discovery",
    held_out_partition: Optional[str] = None,
    min_support: int = 2,
    permutations: int = 999,
    random_state: int = 0,
    exact_limit: int = 40320,
    max_attempts: int = 100_000,
    fdr_method: str = "by",
    max_null_work: int = 20_000_000,
) -> RecurrenceRun:
    """Count external episodes containing all members of each supplied group.

    Discovery is descriptive. In prespecified or holdout mode, all declared
    groups enter one adjustment. External partitioning is the caller's
    responsibility. See docs/recurrence.md for the conditional null.
    """
    if design not in ("discovery", "prespecified", "holdout"):
        raise ContractError("invalid_recurrence_design")
    if design == "holdout":
        _key({"held_out_partition": held_out_partition}, "held_out_partition")
    elif held_out_partition is not None:
        raise ContractError("partition_requires_holdout")
    minimum = validate_integer(min_support, "min_support", minimum=2)
    budget, limit, maximum = reference_budget(permutations, exact_limit, max_null_work)
    cap = bounded_integer(max_attempts, "max_attempts", 100_000)
    seed = validate_integer(random_state, "random_state", minimum=0)
    fdr = validate_fdr_method(fdr_method)
    groups = tuple(sorted(_group(group) for group in groups))
    if len(groups) != len(set(groups)):
        raise ContractError("duplicate_group")
    episodes, totals, count, missing, duplicates, scope = _membership(events)
    sizes = tuple((key, len(values)) for key, values in episodes.items())
    slots = sum(value for _, value in sizes)
    size = exact_size((slots,), limit)
    inspection = len(episodes) * sum(len(group) for group in groups)
    if design != "discovery" and episodes and groups:
        # Rejected proposals also inspect slots. Every accepted table must
        # compare every episode against every member of all declared groups.
        attempts = size if size is not None else cap
        scored = size if size is not None else min(cap, budget)
        check_work(attempts * slots + scored * inspection, maximum)
    warnings, results = set(), []
    if missing:
        warnings.add("missing_episode")
    if design == "discovery":
        warnings.add("discovery_only")
    for group in groups:
        evidence = tuple(
            GroupEpisode(
                key,
                tuple(members[a] for a in group),
                scope.namespace,
                scope.access_tier,
            )
            for key, members in episodes.items()
            if all(a in members for a in group)
        )
        n = len(evidence)
        results.append(
            RecurrenceResult(
                group,
                n,
                n if n >= minimum else 0,
                evidence,
                "recurrent" if n >= minimum else "insufficient_support",
                () if n >= minimum else ("insufficient_support",),
                namespace=scope.namespace,
                access_tier=scope.access_tier,
            )
        )
    method, attempts, accepted, family = "not_tested", 0, 0, 0
    if not episodes:
        warnings.add("no_episode_membership")
    if design != "discovery" and episodes and groups:
        method, attempts, accepted, results = _reference(
            totals,
            tuple(n for _, n in sizes),
            groups,
            results,
            minimum,
            budget,
            size is not None,
            seed,
            cap,
        )
        if method == "exhausted":
            warnings.add("accepted_draw_budget_not_reached")
        else:
            results, family = _adjust(results, fdr)
    warnings = tuple(sorted(warnings))
    null_id = "uniform_simple_incidence" if method != "not_tested" else "not_tested"
    context = SearchContext(
        discovery_or_confirmation="confirmation" if family else "discovery",
        features_tested=("group_episode_recurrence",),
        candidates_tested=family,
        held_out_partition=held_out_partition,
        correction=fdr if family else "none",
    )
    annotated = []
    for result in results:
        parameters = sampling_parameters(method, accepted, result.exceedances, seed)
        parameters.update(
            design=design,
            attempts=attempts,
            accepted=accepted,
            min_support=minimum,
            family="all_declared_groups",
            experimental=True,
        )
        model = NullModel(
            null_id,
            parameters,
            ("actor_episode_counts", "episode_sizes", "binary_actor_episode_incidence"),
            (
                "uniform_simple_tables_given_margins",
                "groups_fixed_before_evaluation",
                "eligibility_unrestricted_within_margins",
            ),
        )
        annotated.append(
            replace(
                result,
                warnings=result.warnings + warnings,
                null_model=model,
                search_context=context,
            )
        )
    return RecurrenceRun(
        tuple(annotated),
        design,
        held_out_partition,
        minimum,
        totals,
        sizes,
        count,
        missing,
        duplicates,
        null_id,
        method,
        fdr if family else "none",
        family,
        attempts,
        accepted,
        budget,
        seed if method in ("monte_carlo", "exhausted") else None,
        warnings,
        scope.namespace,
        scope.access_tier,
    )


def group_jaccard(predicted: Iterable[str], reference: Iterable[str]) -> float:
    """Member-set intersection divided by union for two nontrivial groups."""
    a, b = set(_group(predicted)), set(_group(reference))
    return len(a & b) / len(a | b)


def group_f1(predicted: Iterable[str], reference: Iterable[str]) -> float:
    """Member-set F1 for a single predicted and a single reference group."""
    a, b = set(_group(predicted)), set(_group(reference))
    return 2 * len(a & b) / (len(a) + len(b))


def precision_at_budget(
    ranked: Iterable, reference: Iterable, budget: int
) -> Optional[float]:
    """Fraction of unique reviewed groups matching an exact reference group."""
    budget = validate_integer(budget, "budget", minimum=1)
    truth = {_group(group) for group in reference}
    selected = set()
    for group in ranked:
        selected.add(_group(group))
        if len(selected) >= budget:
            break
    return len(selected & truth) / len(selected) if selected else None
