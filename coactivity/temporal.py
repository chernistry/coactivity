"""A split scan for fully observed counts with predeclared seasonal strata."""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from itertools import islice, permutations, product
from typing import Iterable, Optional

import numpy as np

from coactivity._reference import sampling_parameters
from coactivity.core.stats_utils import validate_integer
from coactivity.provenance import content_hash
from coactivity.schema import (
    ClaimCeiling,
    ContractError,
    NullModel,
    Record,
    SearchContext,
)

_MAX_BINS = 4096
_MAX_DRAWS = 100_000
_MAX_EXACT = 10_000
_MAX_VISITS = 5_000_000


@dataclass(frozen=True)
class ChangePointResult(Record):
    """The split is the number of bins on the left, with ties resolved early."""

    status: str
    n_bins: int
    n_strata: int
    min_segment: int
    tested_cuts: int
    design_hash: str
    split: Optional[int] = None
    before_total: Optional[int] = None
    after_total: Optional[int] = None
    before_rate: Optional[float] = None
    after_rate: Optional[float] = None
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    method: str = "not_run"
    exact_denominator: Optional[int] = None
    draws: Optional[int] = None
    exceedances: Optional[int] = None
    seed: Optional[int] = None
    rng: Optional[str] = None
    claim_ceiling: ClaimCeiling = ClaimCeiling.NONE
    warnings: tuple[str, ...] = ()
    null: str = "uniform_within_stratum_bin_permutations"
    preserves: tuple[str, ...] = (
        "stratum_at_each_bin",
        "count_multiset_within_each_stratum",
        "candidate_cut_set",
    )
    assumptions: tuple[str, ...] = (
        "fully_observed_equal_duration_and_exposure_bins",
        "strata_and_minimum_segment_predeclared",
        "joint_invariance_under_independent_permutations_within_strata",
    )
    correction: str = "max_statistic"
    null_model: NullModel = field(init=False)
    search_context: SearchContext = field(init=False)

    def __post_init__(self):
        parameters = sampling_parameters(
            self.method,
            self.exact_denominator or self.draws,
            self.exceedances,
            self.seed,
        )
        parameters.update(
            min_segment=self.min_segment,
            design_hash=self.design_hash,
            n_bins=self.n_bins,
            n_strata=self.n_strata,
            family="all_cuts_with_minimum_segment",
            experimental=True,
        )
        model = NullModel(self.null, parameters, self.preserves, self.assumptions)
        search = SearchContext(
            features_tested=("absolute_before_after_rate_difference",),
            candidates_tested=self.tested_cuts,
            correction=self.correction,
        )
        object.__setattr__(self, "null_model", model)
        object.__setattr__(self, "search_context", search)


def _bounded(values):
    if isinstance(values, (str, bytes, Mapping, Set)):
        raise ContractError("expected_ordered_bins")
    try:
        result = list(islice(values, _MAX_BINS + 1))
    except TypeError:
        raise ContractError("expected_ordered_bins") from None
    if len(result) > _MAX_BINS:
        raise ContractError("change_point_bin_limit")
    return result


def _integer(value, name, lower, upper):
    try:
        value = validate_integer(value, name, minimum=lower)
    except (TypeError, ValueError):
        raise ContractError(f"invalid_{name}") from None
    if value > upper:
        raise ContractError(f"invalid_{name}")
    return value


def _scan(values, total, minimum):
    """Maximize the rational absolute difference without float tie errors."""
    n = len(values)
    prefix = sum(values[: minimum - 1])
    best_num, best_den, best_cut, best_total = -1, 1, None, None
    tied = False
    for cut in range(minimum, n - minimum + 1):
        prefix += values[cut - 1]
        numerator = abs(n * prefix - cut * total)
        denominator = cut * (n - cut)
        comparison = numerator * best_den - best_num * denominator
        if comparison > 0:
            best_num, best_den = numerator, denominator
            best_cut, best_total, tied = cut, prefix, False
        elif comparison == 0:
            tied = True
    return best_num, best_den, best_cut, best_total, tied


def _enumeration_size(groups, n):
    # Count permutations of positions even when count values repeat. Stop
    # multiplying as soon as the full enumeration cannot fit the budget.
    size = 1
    limit = min(_MAX_EXACT, _MAX_VISITS // n)
    for positions in groups:
        for factor in range(2, len(positions) + 1):
            size *= factor
            if size > limit:
                return None
    return size


def _reference(values, groups, exact, draws, seed):
    """Yield one reusable buffer. Each assignment starts from original bins."""
    groups = [group for group in groups if len(group) > 1]
    trial = values.copy()
    if exact:
        assignments = product(*(permutations(group) for group in groups))
    else:
        rng = np.random.Generator(np.random.PCG64(seed))
        assignments = (
            (rng.permutation(group).tolist() for group in groups) for _ in range(draws)
        )
    for assignment in assignments:
        for group, sources in zip(groups, assignment):
            for target, source in zip(group, sources):
                trial[target] = values[source]
        yield trial


def seasonal_change_point(
    counts: Iterable[int],
    strata: Iterable[str],
    *,
    min_segment: int = 2,
    draws: int = 999,
    seed: int = 0,
    method: str = "auto",
) -> ChangePointResult:
    """Scan the largest absolute change in mean count per equally exposed bin.

    Provide chronological, fully observed bins and a prespecified seasonal
    label per bin. Every reference permutation rescans every admissible split.
    Exact enumeration includes the identity. Monte Carlo samples with
    replacement and applies the plus-one rule. See docs/seasonal-change.md.
    """
    if not isinstance(method, str) or method not in ("auto", "exact", "monte_carlo"):
        raise ContractError("invalid_change_point_method")
    minimum = _integer(min_segment, "min_segment", 2, _MAX_BINS)
    draws = _integer(draws, "draws", 1, _MAX_DRAWS)
    seed = _integer(seed, "seed", 0, 2**64 - 1)
    values = [_integer(x, "count", 0, 2**63 - 1) for x in _bounded(counts)]
    labels = _bounded(strata)
    n = len(values)
    if n != len(labels):
        raise ContractError("misaligned_strata")
    grouped = {}
    for index, label in enumerate(labels):
        if (
            not isinstance(label, str)
            or not label
            or len(label) > 4096
            or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in label)
        ):
            raise ContractError("invalid_stratum")
        grouped.setdefault(label, []).append(index)
    groups = list(grouped.values())
    common = dict(
        n_bins=n,
        design_hash=content_hash({"strata": labels, "min_segment": minimum}),
        n_strata=len(groups),
        min_segment=minimum,
        tested_cuts=max(0, n - 2 * minimum + 1),
    )
    if n < 2 * minimum:
        return ChangePointResult(
            status="insufficient_support",
            warnings=("no_eligible_cut",),
            correction="none",
            **common,
        )

    denominator = _enumeration_size(groups, n)
    if method == "exact" and denominator is None:
        raise ContractError("change_point_exact_limit")
    exact = method != "monte_carlo" and denominator is not None
    if not exact and n * draws > _MAX_VISITS:
        raise ContractError("change_point_draw_work_limit")

    total = sum(values)
    num, den, cut, before, tied = _scan(values, total, minimum)
    hits = 0
    distinct_score = False
    for trial in _reference(values, groups, exact, draws, seed):
        other_num, other_den, *_ = _scan(trial, total, minimum)
        comparison = other_num * den - num * other_den
        hits += comparison >= 0
        distinct_score |= comparison != 0
    probability = hits / denominator if exact else (hits + 1) / (draws + 1)
    varied = any(len({values[i] for i in group}) > 1 for group in groups)
    degenerate = not varied or (exact and not distinct_score)
    warnings = ["split_selected_in_sample"]
    if tied:
        warnings.append("tied_maximum_earliest_cut")
    if not varied:
        warnings.append("no_within_stratum_variation")
    elif not distinct_score:
        warnings.append(
            "constant_reference_maximum"
            if exact
            else "sampled_maxima_all_equal_observed"
        )
    return ChangePointResult(
        status="degenerate" if degenerate else "tested",
        split=cut,
        before_total=before,
        after_total=total - before,
        before_rate=before / cut,
        after_rate=(total - before) / (n - cut),
        statistic=num / den,
        p_value=probability,
        method="exact" if exact else "monte_carlo",
        exact_denominator=denominator if exact else None,
        draws=None if exact else draws,
        exceedances=hits,
        seed=None if exact else seed,
        rng=None if exact else "PCG64",
        claim_ceiling=ClaimCeiling.NONE if degenerate else ClaimCeiling.ALIGNMENT,
        warnings=tuple(warnings),
        **common,
    )
