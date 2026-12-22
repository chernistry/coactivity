"""Conditional order test with external episode starts and strata."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from itertools import chain, permutations as arrangements
from typing import Optional

import numpy as np

from coactivity._reference import (
    check_work,
    exact_size,
    reference_budget,
    PairTestRecord,
    sampling_parameters,
)
from coactivity.core.stats_utils import validate_fdr_method, validate_integer
from coactivity.order import (
    OrderEvidence,
    _adjust,
    _pair_details,
    _pair_evidence,
    _prepare,
)
from coactivity.provenance import content_hash
from coactivity.schema import AccessTier, ContractError, Record, utc_timestamp


@dataclass(frozen=True)
class LatencyResult(PairTestRecord):
    actor_a: str
    actor_b: str
    x: int
    n_ties: int
    support: int
    duplicate_count: int
    statistic: int
    expected_null: Optional[float]
    pvalue: Optional[float]
    qvalue: Optional[float]
    evidence: tuple[OrderEvidence, ...]
    status: str
    warnings: tuple[str, ...]
    family_size: int
    fdr_method: str
    min_support: int
    method: str
    permutations: int
    exceedances: Optional[int]
    random_state: Optional[int]
    stratum_sizes: tuple[tuple[str, int], ...]
    design_hash: str
    null: str = "exchangeable_within_stratum_delays"
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC

    def __post_init__(self):
        self._record_test(
            feature="absolute_untied_order_imbalance",
            parameters=dict(
                **sampling_parameters(
                    self.method, self.permutations, self.exceedances, self.random_state
                ),
                design_hash=self.design_hash,
                stratum_sizes=self.stratum_sizes,
                min_support=self.min_support,
                family="all_pairs_reaching_shared_minimum_before_ties",
                experimental=True,
            ),
            preserves=(
                "pair_episode_membership",
                "episode_starts",
                "actor_a_delays",
                "stratified_actor_b_delay_and_precision_multisets",
            ),
            assumptions=(
                "external_starts_and_strata",
                "actor_b_assignments_exchangeable_within_strata_given_actor_a_and_membership",
            ),
        )

    @property
    def event_ids(self) -> tuple[str, ...]:
        return tuple(key for e in self.evidence for key in (e.event_a_id, e.event_b_id))


@dataclass(frozen=True)
class LatencyRun(Record):
    pairs: tuple[LatencyResult, ...]
    n_events: int
    n_missing_episode: int
    n_unusable_time: int
    duplicate_count: int
    candidate_pairs: int
    family_size: int
    warnings: tuple[str, ...]
    design_hash: str
    random_state: int
    permutations: int
    exact_limit: int
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC


def _design(panel, episode_starts, strata):
    if not isinstance(episode_starts, Mapping) or (
        strata is not None and not isinstance(strata, Mapping)
    ):
        raise ContractError("expected_episode_mappings")
    design = {}
    for episode, participants in panel.episodes.items():
        if episode not in episode_starts:
            raise ContractError("missing_episode_start")
        anchor = utc_timestamp(episode_starts[episode])
        if any(event.event_time < anchor for event in participants.values()):
            raise ContractError("event_before_episode_start")
        stratum = "all" if strata is None else strata.get(episode)
        if not isinstance(stratum, str) or not stratum:
            raise ContractError("missing_or_invalid_stratum")
        design[episode] = (anchor, stratum)
    return design


def _blocks(episodes, design):
    groups = defaultdict(list)
    for episode in episodes:
        groups[design[episode][1]].append(episode)
    return sorted(groups.items())


def _assignments(blocks, exact, draws, seed):
    offset = 0
    indices = []
    for _, block in blocks:
        indices.append(range(offset, offset + len(block)))
        offset += len(block)
    if exact:
        # Non-singleton blocks number at most floor(log2(exact_limit)).
        # Stream assignments into a single buffer, including singleton slots.
        order = list(range(offset))
        variable = [block for block in indices if len(block) > 1]

        def visit(depth):
            if depth == len(variable):
                yield order
                return
            block = variable[depth]
            for assignment in arrangements(block):
                order[block.start : block.stop] = assignment
                yield from visit(depth + 1)

        yield from visit(0)
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        for _ in range(draws):
            yield chain.from_iterable(rng.permutation(block) for block in indices)


def _delays(panel, design, blocks, actor):
    observations = []
    for _, episodes in blocks:
        for episode in episodes:
            event = panel.episodes[episode][actor]
            delta = event.event_time - design[episode][0]
            observations.append(
                (delta // timedelta(microseconds=1), event.precision_ms * 1000)
            )
    return observations


def _imbalance(x, n):
    # A single sign is uninformative. Apply the same rule to every assignment.
    return abs(2 * x - n) if n >= 2 else 0


def _score(left, right, assignment):
    x = n = 0
    for (a, pa), i in zip(left, assignment):
        b, pb = right[i]
        if a != b and abs(a - b) >= max(pa, pb):
            n += 1
            x += int(a < b)
    return _imbalance(x, n)


def _analyze(
    panel, actors, evidence, design, budget, seed, limit, minimum, fdr, design_hash
):
    blocks = _blocks((item.episode_id for item in evidence), design)
    x, n, ties, duplicates, warnings = _pair_details(panel, actors, evidence)
    observed = _imbalance(x, n)
    expected = pvalue = hits = used_seed = None
    method, status, count = "not_tested", "insufficient_support", 0
    # Selection on observed untied counts could change under reassignment.
    # Condition on the permutation-invariant set of shared episodes instead.
    if len(evidence) >= minimum:
        size = exact_size((len(block) for _, block in blocks), limit)
        exact = size is not None
        method = "exact" if exact else "monte_carlo"
        used_seed = None if exact else seed
        count = size if exact else budget
        left, right = (_delays(panel, design, blocks, actor) for actor in actors)
        hits = total = 0
        varying = False
        for assignment in _assignments(blocks, exact, count, seed):
            score = _score(left, right, assignment)
            hits += int(score >= observed)
            total += score
            varying |= score != observed
        expected = total / count
        pvalue = hits / count if exact else (hits + 1) / (count + 1)
        if not varying:
            warnings.add("constant_reference" if exact else "no_variation_in_draws")
        status = "tested"
        if n < 2:
            status = "uninformative"
            warnings.add("fewer_than_two_untied")
    return LatencyResult(
        *actors,
        x,
        ties,
        n,
        duplicates,
        observed,
        expected,
        pvalue,
        None,
        tuple(evidence),
        status,
        tuple(sorted(warnings)),
        0,
        fdr,
        minimum,
        method,
        count,
        hits,
        used_seed,
        tuple((key, len(block)) for key, block in blocks),
        design_hash,
        namespace=panel.namespace,
        access_tier=panel.access_tier,
    )


def conditional_latency_run(
    events: Iterable,
    episode_starts: Mapping,
    *,
    strata: Optional[Mapping] = None,
    permutations: int = 999,
    random_state: int = 0,
    exact_limit: int = 40320,
    min_support: int = 2,
    fdr_method: str = "by",
    max_null_work: int = 20_000_000,
    max_comparisons: int = 500_000,
) -> LatencyRun:
    """Permute B's first-event delays within prespecified shared-episode strata.

    Conditional on A and both delay multisets, B's labels must be uniformly
    exchangeable within each stratum. Each permutation re-evaluates ties.
    min_support counts shared episodes BEFORE ties. See docs/latency.md.
    """
    budget, limit, maximum = reference_budget(permutations, exact_limit, max_null_work)
    seed = validate_integer(random_state, "random_state", minimum=0)
    minimum = validate_integer(min_support, "min_support", minimum=1)
    fdr = validate_fdr_method(fdr_method)
    panel = _prepare(events)
    design = _design(panel, episode_starts, strata)
    design_hash = content_hash(design)
    evidence = _pair_evidence(panel, max_comparisons)
    # Preflight every pair before starting the first reference. No partial
    # family is returned when the requested joint experiment exceeds budget.
    work = 0
    for items in evidence.values():
        if len(items) >= minimum:
            blocks = _blocks((item.episode_id for item in items), design)
            size = exact_size((len(block) for _, block in blocks), limit)
            work += len(items) * (size if size is not None else budget)
            check_work(work, maximum)
    pairs, family = _adjust(
        [
            _analyze(
                panel,
                actors,
                evidence[actors],
                design,
                budget,
                seed,
                limit,
                minimum,
                fdr,
                design_hash,
            )
            for actors in sorted(evidence)
        ],
        fdr,
    )
    return LatencyRun(
        pairs,
        panel.n_events,
        panel.n_missing_episode,
        panel.n_unusable_time,
        sum(panel.repeats.values()),
        len(pairs),
        family,
        panel.warnings,
        design_hash,
        seed,
        budget,
        limit,
        panel.namespace,
        panel.access_tier,
    )


def complete_latency_run(
    events, episode_starts, *, episode_stops, actors, strata=None, **options
):
    """Condition on a complete, balanced, externally scheduled observation panel."""
    from coactivity.schema import Event, _label
    from itertools import islice

    if (
        not isinstance(episode_starts, Mapping)
        or not isinstance(episode_stops, Mapping)
        or not episode_starts
    ):
        raise ContractError("declared_exposure_required")
    if set(episode_starts) != set(episode_stops) or len(episode_starts) > 100_000:
        raise ContractError("incomplete_exposure_schedule")
    if isinstance(actors, (str, bytes)):
        raise ContractError("invalid_latency_actors")
    labels = tuple(_label(a, "actor") for a in islice(actors, 1001))
    if not 2 <= len(labels) <= 1000 or len(set(labels)) != len(labels):
        raise ContractError("invalid_latency_actors")
    schedule = {
        _label(k, "episode"): (utc_timestamp(start), utc_timestamp(episode_stops[k]))
        for k, start in episode_starts.items()
    }
    spans = sorted(schedule.values())
    if any(stop <= start for start, stop in spans) or any(
        a[1] > b[0] for a, b in zip(spans, spans[1:])
    ):
        raise ContractError("invalid_exposure_intervals")
    if strata is not None and (
        not isinstance(strata, Mapping) or set(strata) != set(schedule)
    ):
        raise ContractError("incomplete_exposure_strata")
    conditions = {}
    for key, (start, stop) in schedule.items():
        label = "all" if strata is None else _label(strata[key], "stratum")
        conditions[key] = content_hash(
            [label, (stop - start) // timedelta(microseconds=1)]
        )
    rows = tuple(islice(events, 100_001))
    if len(rows) > 100_000:
        raise ContractError("latency_event_limit")
    members = set(labels)
    observed = set()
    seen = set()
    clocks = []
    for row in rows:
        if (
            not isinstance(row, Event)
            or row.actor_id not in members
            or row.episode_id not in schedule
            or row.event_id in seen
            or row.time_quality.kind != "event"
            or row.time_quality.precision_ms is None
        ):
            raise ContractError("invalid_exposure_observation")
        start, stop = schedule[row.episode_id]
        if (
            not start <= row.event_time < stop
            or not row.event_time <= row.observed_time <= stop
        ):
            raise ContractError("event_outside_observation_interval")
        observed.add((row.episode_id, row.actor_id))
        seen.add(row.event_id)
        clocks.append(
            (
                row.event_id,
                row.episode_id,
                row.actor_id,
                row.event_time,
                row.observed_time,
                row.time_quality,
            )
        )
    if len(observed) != len(labels) * len(schedule):
        raise ContractError("incomplete_response_panel")
    run = conditional_latency_run(rows, episode_starts, strata=conditions, **options)
    return CompleteLatency(
        run,
        tuple(sorted(labels)),
        content_hash([sorted(clocks), schedule, conditions]),
        run.namespace,
        run.access_tier,
    )


@dataclass(frozen=True)
class CompleteLatency(Record):
    run: LatencyRun
    actors: tuple[str, ...]
    design_and_events_hash: str
    namespace: str
    access_tier: AccessTier
