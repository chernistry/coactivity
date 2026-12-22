"""Experimental paired timing forecasts for prespecified service episodes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import islice
from statistics import median_low
from typing import Optional

from coactivity._reference import bounded_integer
from coactivity._version import __version__
from coactivity.interchange import _check_access
from coactivity.provenance import ProvenanceRecord, content_hash, make_record, stable_id
from coactivity.schema import (
    AccessTier,
    ClaimCeiling,
    ContractError,
    Event,
    EvidenceResult,
    NullModel,
    Record,
    SearchContext,
    Support,
    TimeKind,
    _label,
)

_US = timedelta(microseconds=1)
_EMPTY_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class EpisodeLoss(Record):
    episode_id: str
    trigger_error_us: int
    relay_error_us: int


@dataclass(frozen=True)
class ExposureComparison(Record):
    """Positive gain means lower held-out absolute error for the relay clock."""

    trigger_delay_us: int
    relay_delay_us: int
    trigger_mae_seconds: float
    relay_mae_seconds: float
    gain_seconds: float
    leave_one_out_gain_range_seconds: tuple[float, float]
    losses: tuple[EpisodeLoss, ...]


@dataclass(frozen=True)
class ExposureRun(Record):
    status: str
    issues: tuple[str, ...]
    training_support: int
    holdout_support: int
    comparison: Optional[ExposureComparison]
    evidence: EvidenceResult
    snapshot: ProvenanceRecord


def _bounded(items, name, limit):
    if isinstance(items, (str, bytes, Mapping)):
        raise ContractError(f"invalid_{name}")
    try:
        values = tuple(islice(items, limit + 1))
    except TypeError:
        raise ContractError(f"invalid_{name}") from None
    if len(values) > limit:
        raise ContractError(f"{name}_limit_exceeded")
    return values


def _partition(values):
    ids = tuple(
        sorted(_label(x, "episode_id") for x in _bounded(values, "episodes", 4096))
    )
    if not ids or len(set(ids)) != len(ids):
        raise ContractError("expected_unique_declared_episodes")
    return ids


def _episode(rows, roles, duplicates):
    if any(e.event_id in duplicates for e in rows):
        return "duplicate_event_id"
    by_actor = {e.actor_id: e for e in rows}
    if len(by_actor) != len(rows):
        return "duplicate_episode_role"
    if len(rows) != 3:
        return "missing_episode_role"
    trigger, relay, response = (by_actor[key] for key in roles)
    if any(
        e.event_type != "exposure" or e.target_id != response.actor_id
        for e in (trigger, relay)
    ):
        return "unverified_exposure_target"
    if response.event_type != "response":
        return "missing_response"
    if any(
        e.time_quality.kind != TimeKind.EVENT or e.time_quality.precision_ms is None
        for e in rows
    ):
        return "unusable_event_clock"
    if any(e.observed_time < e.event_time for e in rows):
        return "observation_before_event"
    for first, second in ((trigger, relay), (relay, response)):
        gap = (second.event_time - first.event_time) // _US
        if (
            gap
            <= max(first.time_quality.precision_ms, second.time_quality.precision_ms)
            * 1000
        ):
            return "unresolved_clock_order"
    if max(trigger.observed_time, relay.observed_time) >= response.event_time:
        return "exposure_observed_too_late"
    return None


def _panel(events, roles, train, holdout, max_access):
    try:
        limit = AccessTier(max_access)
    except ValueError:
        raise ContractError("invalid_access_limit") from None
    rows = _bounded(events, "events", 30_000)
    groups = {key: [] for key in train + holdout}
    issues = set()
    for e in rows:
        if not isinstance(e, Event):
            raise ContractError("exposure_requires_normalized_events")
        _check_access(e, limit)
        if e.episode_id is None:
            issues.add("unassigned_event")
            continue
        if e.episode_id not in groups or e.actor_id not in roles:
            raise ContractError("undeclared_exposure_input")
        groups[e.episode_id].append(e)
    if len({(e.namespace, e.layer, e.source_system) for e in rows}) > 1:
        raise ContractError("exposure_requires_one_namespace_layer_and_source")
    tier = max(
        (e.access_tier for e in rows), key=tuple(AccessTier).index, default=limit
    )
    duplicates = {k for k, n in Counter(e.event_id for e in rows).items() if n > 1}
    complete = {}
    for key, group in groups.items():
        reason = _episode(group, roles, duplicates)
        if reason:
            issues.add(reason)
            continue
        index = {e.actor_id: e for e in group}
        complete[key] = tuple(index[actor] for actor in roles)
    timeline = sorted(
        (tr.event_time, response.observed_time) for tr, _, response in complete.values()
    )
    if any(end >= start for (_, end), (start, _) in zip(timeline, timeline[1:])):
        issues.add("overlapping_episodes")
    last_train = max(
        (complete[k][2].observed_time for k in train if k in complete), default=None
    )
    first_test = min(
        (complete[k][0].event_time for k in holdout if k in complete), default=None
    )
    if last_train and first_test and last_train >= first_test:
        issues.add("training_not_available_before_holdout")
    ordered = tuple(sorted(rows, key=lambda e: (e.event_id, content_hash(e))))
    return ordered, tier, complete, issues


def _delays(triple):
    trigger, relay, response = triple
    return (
        (response.event_time - trigger.event_time) // _US,
        (response.event_time - relay.event_time) // _US,
    )


def _compare(training, holdout):
    # Fit both constant-delay forecasts before reading held-out outcomes.
    trigger, relay = map(median_low, zip(*(_delays(t) for t in training)))
    losses = []
    for key, triple in holdout:
        x, y = _delays(triple)
        losses.append(EpisodeLoss(key, abs(x - trigger), abs(y - relay)))
    gains = [r.trigger_error_us - r.relay_error_us for r in losses]
    total, n = sum(gains), len(gains)
    divisor = (n - 1) * 1_000_000
    return ExposureComparison(
        trigger,
        relay,
        sum(r.trigger_error_us for r in losses) / (n * 1_000_000),
        sum(r.relay_error_us for r in losses) / (n * 1_000_000),
        total / (n * 1_000_000),
        ((total - max(gains)) / divisor, (total - min(gains)) / divisor),
        tuple(losses),
    )


def compare_exposure(
    events: Iterable[Event],
    *,
    trigger_actor: str,
    relay_actor: str,
    response_actor: str,
    train_episodes: Iterable[str],
    holdout_episodes: Iterable[str],
    min_train: int = 5,
    min_holdout: int = 5,
    max_access: AccessTier = AccessTier.PUBLIC,
) -> ExposureRun:
    """Compare training-only delay predictions on the same held-out episodes.

    Supply exactly two observed, targeted exposures and a response in every
    declared episode. See docs/exposure.md for the event and timing contract.
    The comparison is predictive only and supplies no hypothesis test.
    """
    roles = tuple(
        _label(a, "actor_id") for a in (trigger_actor, relay_actor, response_actor)
    )
    if len(set(roles)) != 3:
        raise ContractError("expected_three_distinct_roles")
    train, holdout = _partition(train_episodes), _partition(holdout_episodes)
    if not set(train).isdisjoint(holdout):
        raise ContractError("overlapping_exposure_partitions")
    min_train = bounded_integer(min_train, "min_train", 4096, minimum=2)
    min_holdout = bounded_integer(min_holdout, "min_holdout", 4096, minimum=2)
    rows, tier, complete, issues = _panel(events, roles, train, holdout, max_access)
    training = [complete[k] for k in train if k in complete]
    evaluation = [(k, complete[k]) for k in holdout if k in complete]
    if len(training) < min_train or len(evaluation) < min_holdout:
        issues.add("insufficient_support")
    comparison = None if issues else _compare(training, evaluation)
    status = "abstained" if issues else "compared"
    issues = tuple(sorted(issues))
    snapshot = make_record("exposure_snapshot", {}, [], rows, access_tier=tier)
    design = dict(
        roles=roles,
        training=train,
        holdout=holdout,
        min_train=min_train,
        min_holdout=min_holdout,
        training_support=len(training),
        holdout_support=len(evaluation),
        status=status,
        estimator="lower_median_delay_us",
        loss="paired_absolute_error_us",
        experimental=True,
    )
    if comparison:
        design["comparison"] = comparison.to_dict()
    null = NullModel(
        "not_tested",
        design,
        assumptions=(
            "independent_externally_defined_episodes",
            "observed_recipient_exposures",
            "stable_delays_across_partitions",
            "prespecified_roles_and_partitions",
        ),
    )
    search = SearchContext(
        features_tested=("paired_holdout_timing_gain_seconds",),
        candidates_tested=1,
        held_out_partition=stable_id("holdout", holdout),
        correction="holdout",
    )
    event_ids = tuple(sorted(e.event_id for _, triple in evaluation for e in triple))
    data = dict(
        capability_id="CAP-DIFFUSION",
        candidate_id=stable_id(
            "exposure", [rows[0].namespace if rows else "local", roles]
        ),
        claim_ceiling=ClaimCeiling.ALIGNMENT if comparison else ClaimCeiling.NONE,
        support=Support(
            episodes=len(evaluation),
            events=len(event_ids),
            actors=3 if evaluation else 0,
        ),
        event_ids=event_ids,
        null_model=null,
        search_context=search,
        effect_size=comparison.gain_seconds if comparison else None,
        alternatives=tuple(
            dict(hypothesis=h, test_status="not_tested")
            for h in (
                "common broadcast",
                "shared scheduler or queue",
                "unmeasured exposure",
            )
        ),
        warnings=issues + ("predictive_only", "no_causal_attribution"),
        provenance_ids=(snapshot.provenance_id,),
        access_tier=tier,
        namespace=rows[0].namespace if rows else "local",
        created_at=max(e.observed_time for e in rows) if rows else _EMPTY_EPOCH,
        software_version=__version__,
    )
    evidence = EvidenceResult(result_id=stable_id("result", data), **data)
    return ExposureRun(
        status, issues, len(training), len(evaluation), comparison, evidence, snapshot
    )


def relay_timing_test(
    events,
    *,
    strata,
    permutations=999,
    random_state=0,
    exact_limit=40320,
    max_null_work=20_000_000,
    **options,
):
    """Test a frozen relay forecast on later episodes under conditional exchangeability.

    Compare relay offsets only within prespecified broadcast strata. All
    assignments must preserve observation before response and clock order.
    No assumption of causation or estimates for unobserved recipients.
    """
    from dataclasses import replace
    from coactivity._reference import (
        reference_budget,
        exact_size,
        check_work,
        sampling_parameters,
    )
    from coactivity.latency import _assignments, _blocks
    from coactivity.core.stats_utils import validate_integer

    draws, limit, maximum = reference_budget(permutations, exact_limit, max_null_work)
    seed = validate_integer(random_state, "random_state", minimum=0)
    events = _bounded(events, "events", 30_000)
    run = compare_exposure(events, **options)
    if run.comparison is None:
        return run
    comparison = run.comparison
    holdout = {loss.episode_id for loss in comparison.losses}
    if not isinstance(strata, Mapping) or set(strata) != holdout:
        raise ContractError("holdout_strata_required")
    design = {k: (None, _label(strata[k], "stratum")) for k in holdout}
    blocks = _blocks(sorted(holdout), design)
    size = exact_size((len(keys) for _, keys in blocks), limit)
    count = size or draws
    check_work(len(holdout) * count, maximum)
    panel = {k: {} for k in holdout}
    for row in events:
        if row.episode_id in holdout:
            panel[row.episode_id][row.actor_id] = row
    offsets, responses = [], []
    for _, keys in blocks:
        bounds = []
        for key in keys:
            trigger, relay, response = [
                panel[key][options[name + "_actor"]]
                for name in ("trigger", "relay", "response")
            ]
            offset = (relay.event_time - trigger.event_time) // _US
            observed = (relay.observed_time - trigger.event_time) // _US
            gap = (response.event_time - trigger.event_time) // _US
            bounds.append(
                (
                    offset,
                    observed,
                    gap,
                    trigger.time_quality.precision_ms * 1000,
                    relay.time_quality.precision_ms * 1000,
                    response.time_quality.precision_ms * 1000,
                )
            )
            offsets.append(offset)
            responses.append(gap)
        if (
            min(b[0] for b in bounds) <= max(b[3] for b in bounds)
            or max(b[1] for b in bounds) >= min(b[2] for b in bounds)
            or max(b[0] + b[4] for b in bounds) >= min(b[2] for b in bounds)
            or max(b[0] for b in bounds) >= min(b[2] - b[5] for b in bounds)
        ):
            raise ContractError("inadmissible_relay_reassignment")
    # The broadcast loss is constant. Greater forecast improvement corresponds
    # to smaller total relay loss, including ties on the integer microsecond grid.
    observed = sum(loss.relay_error_us for loss in comparison.losses)
    hits = 0
    for indices in _assignments(blocks, size is not None, count, seed):
        loss = sum(
            abs(t - offsets[i] - comparison.relay_delay_us)
            for t, i in zip(responses, indices)
        )
        hits += int(loss <= observed)
    method = "exact" if size else "monte_carlo"
    p = hits / count if size else (hits + 1) / (count + 1)
    params = dict(run.evidence.null_model.parameters)
    params.update(
        sampling_parameters(method, count, hits, seed),
        strata=tuple(sorted(strata.items())),
    )
    model = NullModel(
        "exchangeable_holdout_relay_offsets",
        params,
        (
            "training_forecasts",
            "response_times",
            "broadcast_times",
            "stratified_relay_offsets",
        ),
        run.evidence.null_model.assumptions
        + ("relay_offsets_exchangeable_given_responses_within_strata",),
    )
    search = replace(
        run.evidence.search_context, discovery_or_confirmation="confirmation"
    )
    data = dict(
        p_value=p,
        deterministic_seed=None if size else seed,
        null_model=model,
        search_context=search,
    )
    evidence = replace(
        run.evidence,
        result_id=stable_id("result", [run.evidence.result_id, data]),
        **data,
    )
    return replace(run, evidence=evidence)
