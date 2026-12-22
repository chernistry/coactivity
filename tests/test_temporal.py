"""Independent rational and full-permutation oracles for the seasonal split scan."""

from fractions import Fraction
from itertools import permutations, repeat
import json

import numpy as np
import pytest

from coactivity.schema import ClaimCeiling, ContractError
from coactivity.temporal import seasonal_change_point


def _difference(data, cut):
    return abs(
        Fraction(sum(data[:cut]), cut) - Fraction(sum(data[cut:]), len(data) - cut)
    )


def _maximum(data, minimum):
    values = [_difference(data, c) for c in range(minimum, len(data) - minimum + 1)]
    return max(values), values.index(max(values)) + minimum


@pytest.mark.parametrize(
    "data,labels,minimum",
    [
        ([0, 0, 1, 1], "aaaa", 2),
        ([4, 1, 3, 0, 2, 2], "abacbc", 2),
        ([2, 0, 0, 1, 7, 7], "ababab", 3),
        ([0, 4, 1, 8, 6, 4, 3], "aabbabb", 2),
    ],
)
def test_rational_reference_filters_every_position_permutation(data, labels, minimum):
    observed, cut = _maximum(data, minimum)
    hits = denominator = 0
    for order in permutations(range(len(data))):
        if any(labels[i] != labels[source] for i, source in enumerate(order)):
            continue
        permuted = [data[source] for source in order]
        hits += _maximum(permuted, minimum)[0] >= observed
        denominator += 1
    result = seasonal_change_point(data, list(labels), min_segment=minimum)
    assert result.method == "exact"
    assert result.draws is result.seed is None
    assert (result.exceedances, result.exact_denominator) == (hits, denominator)
    assert result.p_value == hits / denominator
    assert (result.split, result.statistic) == (cut, float(observed))
    assert result.before_total == sum(data[:cut])
    assert result.after_total == sum(data[cut:])
    assert result.tested_cuts == len(data) - 2 * minimum + 1


def test_corrects_whole_split_scan_instead_of_only_selected_split():
    data = [0, 0, 0, 0, 2, 2]
    reference, chosen = _maximum(data, 2)
    assignments = list(permutations(data))
    fixed = sum(_difference(x, chosen) >= reference for x in assignments)
    scanned = sum(_maximum(x, 2)[0] >= reference for x in assignments)
    result = seasonal_change_point(data, ["service"] * 6)
    assert result.split == chosen == 4
    assert result.exceedances == scanned > fixed
    assert result.correction == "max_statistic"


def test_regular_schedule_can_have_large_descriptive_difference_and_p_one():
    counts = [8, 0, 0] * 3
    result = seasonal_change_point(counts, ["day", "late", "night"] * 3)
    assert result.statistic > 0
    assert result.status == "degenerate"
    assert result.exact_denominator == 6**3
    assert result.p_value == 1
    assert "no_within_stratum_variation" in result.warnings
    assert result.claim_ceiling is ClaimCeiling.NONE
    singletons = seasonal_change_point(counts, [str(i) for i in range(len(counts))])
    assert singletons.exact_denominator == 1 and singletons.p_value == 1


def test_repeated_slots_planted_step_and_receipt():
    result = seasonal_change_point([1] * 8 + [8] * 8, [str(i) for i in range(8)] * 2)
    assert result.status == "tested"
    assert result.split == 8 and result.tested_cuts == 13
    assert (result.before_rate, result.after_rate, result.statistic) == (1, 8, 7)
    assert (result.exceedances, result.exact_denominator) == (2, 256)
    assert result.p_value == 1 / 128
    receipt = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert receipt["claim_ceiling"] == "alignment"
    assert receipt["preserves"] and receipt["assumptions"]


def test_replay_plus_one_with_independent_monte_carlo_scan():
    counts = [2, 3, 2, 5, 3, 5, 2, 8, 9, 7]
    labels = ["a", "b"] * 5
    rng = np.random.Generator(np.random.PCG64(91))
    observed = _maximum(counts, 2)[0]
    hits = 0
    for _ in range(173):
        trial = counts.copy()
        for i in (0, 1):
            trial[i::2] = rng.permutation(counts[i::2]).tolist()
        hits += _maximum(trial, 2)[0] >= observed
    result = seasonal_change_point(counts, labels, seed=91, draws=173)
    assert result == seasonal_change_point(
        counts, labels, seed=91, draws=173, method="monte_carlo"
    )
    assert result.method == "monte_carlo"
    assert result.exact_denominator is None
    assert (result.seed, result.draws, result.exceedances) == (91, 173, hits)
    assert result.p_value == (hits + 1) / 174


def test_extreme_integer_counts_and_deterministic_ties():
    high = 2**63 - 1
    values = np.array([high - 1, high - 1, high, high], dtype=np.int64)
    result = seasonal_change_point(values, ["slot"] * 4)
    assert result.before_total == 2 * (high - 1) and result.after_total == 2 * high
    assert result.statistic == 1 and result.p_value == 1 / 3
    tied = seasonal_change_point([1] * 6, ["slot"] * 6, min_segment=2)
    assert tied.split == 2 and "tied_maximum_earliest_cut" in tied.warnings


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_unsupported_bins_have_no_estimate_or_inference(n):
    result = seasonal_change_point([1] * n, ["slot"] * n)
    assert result.status == "insufficient_support"
    assert result.tested_cuts == 0
    assert result.split is result.statistic is result.p_value is None
    assert result.claim_ceiling is ClaimCeiling.NONE


@pytest.mark.parametrize(
    "count",
    [
        -1,
        2**63,
        True,
        None,
        np.inf,
        np.nan,
        1.0,
        np.bool_(True),
        np.timedelta64(1, "s"),
    ],
)
def test_invalid_counts_are_never_imputed(count):
    with pytest.raises(ContractError, match="invalid_count"):
        seasonal_change_point([count], ["slot"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "unsupported"},
        {"min_segment": 1},
        {"min_segment": True},
        {"draws": 0},
        {"draws": 100_001},
        {"seed": -1},
        {"seed": 2**64},
    ],
)
def test_arguments_checked_before_early_return(kwargs):
    with pytest.raises(ContractError):
        seasonal_change_point([], [], **kwargs)


def test_bad_bins_and_bounded_work():
    with pytest.raises(ContractError, match="misaligned"):
        seasonal_change_point([1, 2], ["one"])
    with pytest.raises(ContractError, match="invalid_stratum"):
        seasonal_change_point([1], [""])
    with pytest.raises(ContractError, match="ordered"):
        seasonal_change_point({1, 2}, ["a", "b"])
    with pytest.raises(ContractError, match="bin_limit"):
        seasonal_change_point(repeat(2), [])
    with pytest.raises(ContractError, match="exact_limit"):
        seasonal_change_point(range(8), ["a"] * 8, method="exact")
    with pytest.raises(ContractError, match="work_limit"):
        seasonal_change_point(
            range(51), ["a"] * 51, method="monte_carlo", draws=100_000
        )


def test_varying_bins_can_have_a_constant_split_statistic():
    data = [1, 2, 3, 4]
    strata = ["am", "am", "pm", "pm"]
    exact = seasonal_change_point(data, strata)
    assert exact.p_value == 1 and exact.status == "degenerate"
    assert exact.claim_ceiling is ClaimCeiling.NONE
    assert "constant_reference_maximum" in exact.warnings
    sampled = seasonal_change_point(data, strata, method="monte_carlo", draws=17)
    assert sampled.p_value == 1
    assert "sampled_maxima_all_equal_observed" in sampled.warnings


@pytest.mark.parametrize("method", ["exact", "monte_carlo"])
def test_reference_and_selection_family_survive_detached_export(method):
    from datetime import datetime, timezone
    from coactivity.schema import EvidenceResult, Support

    data = [2, 4, 1, 7, 6, 9]
    labels = ["day", "night"] * 3
    result = seasonal_change_point(data, labels, method=method, seed=11, draws=57)
    assert result.design_hash != seasonal_change_point(data, labels[::-1]).design_hash
    assert (
        result.design_hash
        != seasonal_change_point(data, labels, min_segment=3).design_hash
    )
    assert result.search_context.candidates_tested == 3
    assert result.search_context.correction == "max_statistic"
    assert result.null_model.parameters["family"] == "all_cuts_with_minimum_segment"
    if method == "exact":
        assert "draws" not in result.null_model.parameters
        assert result.null_model.parameters["enumeration_size"] == 36
    else:
        assert result.null_model.parameters["draws"] == 57
        assert result.null_model.parameters["deterministic_seed"] == 11
    record = EvidenceResult(
        result_id="test",
        capability_id="change",
        candidate_id="service",
        claim_ceiling=result.claim_ceiling,
        support=Support(events=sum(data)),
        null_model=result.null_model,
        search_context=result.search_context,
        created_at=datetime(2028, 1, 1, tzinfo=timezone.utc),
        software_version="test",
        p_value=result.p_value,
        deterministic_seed=result.seed,
    )
    assert EvidenceResult.from_dict(record.to_dict()) == record
