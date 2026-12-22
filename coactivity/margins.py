"""Conditional count-table reference for a predeclared actor universe."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations, permutations as arrangements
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
    PairTestRecord,
    sampling_parameters,
)
from coactivity.core.stats_utils import validate_fdr_method, validate_integer
from coactivity.order import _adjust
from coactivity.schema import AccessTier, ContractError, Record


@dataclass(frozen=True)
class MarginEvidence(Record):
    object_id: str
    event_a_ids: tuple[str, ...]
    event_b_ids: tuple[str, ...]
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC


@dataclass(frozen=True)
class MarginResult(PairTestRecord):
    actor_a: str
    actor_b: str
    support: int
    count_a: int
    count_b: int
    statistic: Optional[float]
    expected_null: Optional[float]
    pvalue: Optional[float]
    qvalue: Optional[float]
    metric: str
    fdr_method: str
    family_size: int
    method: str
    permutations: int
    exceedances: Optional[int]
    random_state: Optional[int]
    evidence: tuple[MarginEvidence, ...]
    status: str
    warnings: tuple[str, ...]
    null: str = "uniform_labeled_count_margins"
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC

    def __post_init__(self):
        self._record_test(
            feature=self.metric,
            parameters=dict(
                **sampling_parameters(
                    self.method, self.permutations, self.exceedances, self.random_state
                ),
                family="all_positive_total_actor_pairs",
                count_a=self.count_a,
                count_b=self.count_b,
                tie_tolerance=1e-12,
                experimental=False,
            ),
            preserves=("actor_event_totals", "object_event_totals", "actor_universe"),
            assumptions=(
                "uniform_object_labels_on_actor_event_slots",
                "repeat_links_allowed",
                "no_unmodeled_restrictions_on_slot_assignments",
            ),
        )

    @property
    def event_ids(self) -> tuple[str, ...]:
        return tuple(
            key for e in self.evidence for key in e.event_a_ids + e.event_b_ids
        )


@dataclass(frozen=True)
class MarginRun(Record):
    pairs: tuple[MarginResult, ...]
    actor_totals: tuple[tuple[str, int], ...]
    object_totals: tuple[tuple[str, int], ...]
    duplicate_count: int
    n_missing_object: int
    candidate_pairs: int
    family_size: int
    warnings: tuple[str, ...]
    namespace: str = "local"
    access_tier: AccessTier = AccessTier.PUBLIC


def _one_object(event):
    objects = _field(event, "object_ids", ())
    if not isinstance(objects, (tuple, list)):
        raise ContractError("invalid_object_ids")
    keys = {_key({"object_id": value}, "object_id") for value in objects}
    if _field(event, "object_id") is not None:
        keys.add(_key(event, "object_id"))
    if len(keys) > 1:
        raise ContractError("multi_object_event_requires_projection")
    return next(iter(keys), None)


def _observations(events, actor_ids):
    universe = set()
    if actor_ids is not None:
        if isinstance(actor_ids, (str, bytes)):
            raise ContractError("invalid_actor_universe")
        for actor in actor_ids:
            _key({"actor_id": actor}, "actor_id")
            if actor in universe:
                raise ContractError("duplicate_actor")
            universe.add(actor)
    seen = {}
    scope = InputScope("margins_require_one_namespace_layer_and_source")
    links = defaultdict(lambda: defaultdict(list))
    repeats = missing = 0
    for event in events:
        scope.include(event)
        actor = _key(event, "actor_id")
        if actor_ids is not None and actor not in universe:
            raise ContractError("actor_outside_universe")
        universe.add(actor)
        key, obj = _key(event, "event_id"), _one_object(event)
        if key in seen:
            if seen[key] != (actor, obj):
                raise ContractError("ambiguous_event_id")
            repeats += 1
            continue
        seen[key] = (actor, obj)
        if obj is None:
            missing += 1
            continue
        links[actor][obj].append(key)
    evidence = {
        actor: {obj: tuple(sorted(ids)) for obj, ids in links[actor].items()}
        for actor in sorted(universe)
    }
    return evidence, repeats, missing, scope


def _scores(rows, cols, shape, upper, metric):
    actors, objects = shape
    counts = np.bincount(rows * objects + cols, minlength=actors * objects)
    rows_by_object = counts.reshape(shape).astype(float)
    if metric == "tfidf_cosine":
        prevalence = np.count_nonzero(rows_by_object, axis=0)
        rows_by_object *= 1 + np.log((1 + actors) / (1 + prevalence))
    gram = rows_by_object @ rows_by_object.T
    lengths = np.sqrt(gram.diagonal())
    norms = lengths[upper[0]] * lengths[upper[1]]
    result = np.full_like(norms, np.nan)
    np.divide(gram[upper], norms, out=result, where=norms > 0)
    return np.clip(result, 0, 1)


def _assignments(cols, size, draws, seed):
    if size is not None:
        return (
            "exact",
            size,
            (np.asarray(p, dtype=np.int64) for p in arrangements(cols)),
        )
    rng = np.random.Generator(np.random.PCG64(seed))
    return "monte_carlo", draws, (rng.permutation(cols) for _ in range(draws))


def margin_run(
    events: Iterable,
    *,
    actor_ids: Optional[Iterable[str]] = None,
    metric: str = "tfidf_cosine",
    permutations: int = 999,
    random_state: int = 0,
    exact_limit: int = 40320,
    fdr_method: str = "by",
    max_null_work: int = 20_000_000,
    max_pairs: int = 100_000,
    max_cells: int = 2_000_000,
) -> MarginRun:
    """Test cosine alignment under uniform actor-to-object event-slot matching.

    Each event supplies one actor and one object. Repeated actor-object links
    with distinct event IDs retain their counts. This null conditions on the
    count margins and allows repeated links. See docs/margins.md.
    """
    if metric not in ("cosine", "tfidf_cosine"):
        raise ContractError("invalid_margin_metric")
    fdr = validate_fdr_method(fdr_method)
    budget, limit, maximum = reference_budget(permutations, exact_limit, max_null_work)
    seed = validate_integer(random_state, "random_state", minimum=0)
    max_pairs = bounded_integer(max_pairs, "max_pairs", 100_000)
    max_cells = bounded_integer(max_cells, "max_cells", 2_000_000)
    links, repeats, missing, scope = _observations(events, actor_ids)
    actors = tuple(links)
    objects = sorted({obj for actor in actors for obj in links[actor]})
    n, m = len(actors), len(objects)
    if n * (n - 1) // 2 > max_pairs or n * m > max_cells:
        raise ContractError("margin_workspace_limit_exceeded")
    index = {obj: j for j, obj in enumerate(objects)}
    actor_totals = tuple((a, sum(map(len, links[a].values()))) for a in actors)
    slots = sum(total for _, total in actor_totals)
    size = exact_size((slots,), limit)
    if sum(total > 0 for _, total in actor_totals) >= 2:
        # Slot permutation, dense table and Gram contractions.
        cost = slots + n * m + n * n * m
        check_work(cost * (size if size is not None else budget), maximum)
    rows = np.repeat(np.arange(n, dtype=np.int64), [total for _, total in actor_totals])
    cols = np.fromiter(
        (
            index[obj]
            for actor in actors
            for obj in sorted(links[actor])
            for _ in links[actor][obj]
        ),
        dtype=np.int64,
    )
    object_totals = tuple(zip(objects, np.bincount(cols, minlength=m).tolist()))
    upper = np.triu_indices(n, k=1)
    observed = _scores(rows, cols, (n, m), upper, metric)
    method, count = "not_tested", 0
    hits = np.zeros(observed.size, dtype=np.int64)
    total = np.zeros_like(observed)
    if np.isfinite(observed).any():
        method, count, assignments = _assignments(cols, size, budget, seed)
        for assignment in assignments:
            values = _scores(rows, assignment, (n, m), upper, metric)
            total += values
            hits += values >= observed - 1e-12
    pairs = []
    add = int(method == "monte_carlo")
    warnings = ("missing_object",) if missing else ()
    for k, ((a, na), (b, nb)) in enumerate(combinations(actor_totals, 2)):
        evidence = tuple(
            MarginEvidence(
                obj, links[a][obj], links[b][obj], scope.namespace, scope.access_tier
            )
            for obj in sorted(links[a].keys() & links[b].keys())
        )
        active = bool(na and nb)
        pairs.append(
            MarginResult(
                actor_a=a,
                actor_b=b,
                count_a=na,
                count_b=nb,
                support=len(evidence),
                statistic=float(observed[k]) if active else None,
                expected_null=float(total[k] / count) if active else None,
                pvalue=(int(hits[k]) + add) / (count + add) if active else None,
                qvalue=None,
                metric=metric,
                fdr_method=fdr,
                family_size=0,
                method=method if active else "not_tested",
                permutations=count if active else 0,
                exceedances=int(hits[k]) if active else None,
                random_state=seed if active and add else None,
                evidence=evidence,
                namespace=scope.namespace,
                access_tier=scope.access_tier,
                status="tested" if active else "inactive_actor",
                warnings=warnings if active else warnings + ("zero_actor_total",),
            )
        )
    pairs, family = _adjust(pairs, fdr)
    return MarginRun(
        pairs,
        actor_totals,
        object_totals,
        repeats,
        missing,
        len(pairs),
        family,
        warnings,
        scope.namespace,
        scope.access_tier,
    )
