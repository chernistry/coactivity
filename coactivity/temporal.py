"""A split scan for fully observed counts with predeclared seasonal strata."""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from fractions import Fraction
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
    _label,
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


@dataclass(frozen=True)
class LocationTest(Record):
    """The no-change hypothesis has split=None. Each scan uses all cuts."""

    split: Optional[int]
    p_value: float
    retained: bool
    seed: Optional[int]
    null_model: NullModel


@dataclass(frozen=True)
class ChangeLocationSet(Record):
    """Unconditional confidence set under the stated single-boundary model."""

    status: str
    confidence_level: float
    n_bins: int
    min_segment: int
    locations: tuple[int, ...]
    includes_no_change: Optional[bool]
    tests: tuple[LocationTest, ...]
    design_hash: str
    counts_hash: str
    search_context: SearchContext
    warnings: tuple[str, ...]
    claim_ceiling: ClaimCeiling = ClaimCeiling.NONE
    capability_id: str = "CAP-POINT"

    @property
    def interval_hull(self) -> Optional[tuple[int, int]]:
        """Envelope of retained integer locations, potentially including rejected cuts."""
        if self.locations:
            return self.locations[0], self.locations[-1]
        return None


def _location_groups(labels, cut):
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault((label, cut is not None and i >= cut), []).append(i)
    return list(groups.values())


def seasonal_location_set(
    counts: Iterable[int],
    strata: Iterable[str],
    *,
    min_segment: int = 2,
    confidence_level: float = 0.95,
    method: str = "auto",
    draws: int = 999,
    seed: int = 0,
    max_work: int = _MAX_VISITS,
) -> ChangeLocationSet:
    """Invert full-scan tests of no change and every prespecified boundary.

    For each hypothesis independently, permute positions within season and
    side of the proposed cut. Coverage needs invariance under that group at
    the true parameter. Report the set even when no change is retained.
    See docs/temporal-location.md for the model and coverage experiment.
    """
    if not isinstance(method, str) or method not in ("auto", "exact", "monte_carlo"):
        raise ContractError("invalid_change_point_method")
    if type(confidence_level) is not float or not 0 < confidence_level < 1:
        raise ContractError("invalid_confidence_level")
    alpha = 1 - Fraction(str(confidence_level))
    minimum = _integer(min_segment, "min_segment", 2, _MAX_BINS)
    draws = _integer(draws, "draws", 1, _MAX_DRAWS)
    seed = _integer(seed, "seed", 0, 2**64 - 1)
    budget = _integer(max_work, "max_work", 1, _MAX_VISITS)
    values = [_integer(x, "count", 0, 2**63 - 1) for x in _bounded(counts)]
    labels = [_label(label, "stratum") for label in _bounded(strata)]
    n = len(values)
    if n != len(labels):
        raise ContractError("misaligned_strata")
    cuts = tuple(range(minimum, n - minimum + 1))
    design = content_hash(
        dict(
            strata=labels,
            min_segment=minimum,
            confidence_level=confidence_level,
            method=method,
            draws=draws,
            seed=seed,
        )
    )
    context = SearchContext(
        features_tested=("absolute_before_after_rate_difference",),
        candidates_tested=len(cuts),
        correction="max_statistic" if cuts else "none",
    )
    common = dict(
        n_bins=n,
        confidence_level=confidence_level,
        min_segment=minimum,
        design_hash=design,
        counts_hash=content_hash(values),
        search_context=context,
    )
    if not cuts:
        return ChangeLocationSet(
            status="insufficient_support",
            locations=(),
            includes_no_change=None,
            tests=(),
            warnings=("no_eligible_cut",),
            **common,
        )
    # Budget the entire inversion before computing any reference statistic.
    work = 0
    plan = []
    for cut in (None,) + cuts:
        groups = _location_groups(labels, cut)
        size = None if method == "monte_carlo" else _enumeration_size(groups, n)
        if size is None and method == "exact":
            raise ContractError("change_point_exact_limit")
        work += n * (size or draws)
        if work > budget:
            raise ContractError("location_set_work_limit")
        plan.append((cut, size))

    total = sum(values)
    num, den, *_ = _scan(values, total, minimum)
    tests = []
    for cut, size in plan:
        groups = _location_groups(labels, cut)
        exact = size is not None
        local_seed = None if exact else (seed + (cut or 0)) % 2**64
        hits = 0
        for trial in _reference(values, groups, exact, draws, local_seed):
            other_num, other_den, *_ = _scan(trial, total, minimum)
            hits += other_num * den >= num * other_den
        top, bottom = (hits, size) if exact else (hits + 1, draws + 1)
        retained = top * alpha.denominator > bottom * alpha.numerator
        params = sampling_parameters(
            "exact" if exact else "monte_carlo", size or draws, hits, local_seed
        )
        params.update(
            hypothesized_split=cut,
            design_hash=design,
            counts_hash=common["counts_hash"],
            min_segment=minimum,
            confidence_level=confidence_level,
            scanned_cuts=len(cuts),
            experimental=True,
        )
        model = NullModel(
            "uniform_season_and_segment_permutations",
            params,
            (
                "season_at_each_bin",
                "counts_within_each_season_and_segment",
                "all_admissible_cuts",
            ),
            (
                "fully_observed_equally_exposed_bins",
                "prespecified_strata_and_minimum",
                "at_most_one_admissible_change",
                "joint_exchangeability_within_season_and_segment",
            ),
        )
        tests.append(LocationTest(cut, top / bottom, retained, local_seed, model))
    locations = tuple(t.split for t in tests[1:] if t.retained)
    warnings = ["unconditional_location_coverage"]
    if tests[0].retained:
        warnings.append("no_change_retained")
    if len(locations) == len(cuts):
        warnings.append("all_locations_retained")
    if locations and len(locations) != locations[-1] - locations[0] + 1:
        warnings.append("disconnected_location_set")
    if any(t.seed is not None for t in tests):
        warnings.append("sampled_coverage_includes_randomization")
    return ChangeLocationSet(
        status="inverted",
        locations=locations,
        includes_no_change=tests[0].retained,
        tests=tuple(tests),
        warnings=tuple(warnings),
        **common,
    )
