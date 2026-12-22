"""Coverage and independent finite-orbit checks for location set inversion."""

from fractions import Fraction
from itertools import combinations, permutations
import json

import numpy as np
import pytest

from coactivity import temporal
from coactivity.schema import ClaimCeiling, ContractError
from coactivity.temporal import seasonal_location_set


def _maximum(x):
    return max(
        abs(Fraction(sum(x[:k]), k) - Fraction(sum(x[k:]), len(x) - k))
        for k in range(2, len(x) - 1)
    )


def test_exact_location_oracle_and_disconnected_set():
    x = (0, 0, 1, 0, 1, 2)
    result = seasonal_location_set(
        x, ["slot"] * len(x), method="exact", confidence_level=0.6
    )
    assert result.locations == (2, 4)
    assert result.interval_hull == (2, 4) and 3 not in result.locations
    assert "disconnected_location_set" in result.warnings
    assert result.includes_no_change is False
    assert result.search_context.candidates_tested == 3
    observed = _maximum(x)
    for test in result.tests:
        reference = []
        for idx in permutations(range(len(x))):
            if test.split is not None and any(
                (i < test.split) != (source < test.split)
                for i, source in enumerate(idx)
            ):
                continue
            reference.append(_maximum(tuple(x[j] for j in idx)))
        hits = sum(score >= observed for score in reference)
        assert test.p_value == hits / len(reference)
        assert test.retained == (Fraction(hits, len(reference)) > Fraction(2, 5))
        assert test.null_model.parameters["enumeration_size"] == len(reference)


def test_exact_95_percent_coverage_over_all_conditional_draws():
    # Split 7 is true. Its orbit contains two zeros and five fives on
    # the left. The remaining two positions have fixed distinct strata.
    samples = [
        [0 if i in zeros else 5 for i in range(7)] + [6, 6]
        for zeros in combinations(range(7), 2)
    ]
    maxima = [_maximum(x) for x in samples]
    covered = 0
    for x, maximum in zip(samples, maxima):
        result = seasonal_location_set(x, ["regular"] * 8 + ["last"], draws=19)
        actual = next(t for t in result.tests if t.split == 7)
        assert actual.null_model.parameters["enumeration_size"] == 5040
        assert actual.p_value == sum(t >= maximum for t in maxima) / 21
        covered += int(7 in result.locations)
    assert covered == 20
    assert Fraction(covered, len(samples)) >= Fraction(95, 100)


def test_repeated_week_is_a_schedule_negative():
    counts = [10, 9, 5, 2, 4, 0, 0] * 2
    labels = list("abcdefg") * 2
    result = seasonal_location_set(counts, labels, method="exact")
    assert result.includes_no_change and result.locations == tuple(range(2, 13))
    assert all(t.p_value == 1 for t in result.tests)
    assert result.claim_ceiling == ClaimCeiling.NONE


def test_sampled_planted_boundary_and_independent_seeded_replay():
    counts = [1] * 10 + [10] * 10
    args = dict(method="monte_carlo", draws=199, seed=21)
    result = seasonal_location_set(counts, ["constant"] * 20, **args)
    assert result == seasonal_location_set(counts, ["constant"] * 20, **args)
    assert not result.includes_no_change
    assert 10 in result.locations and len(result.locations) < 17
    test = next(t for t in result.tests if t.split == 8)
    rng = np.random.Generator(np.random.PCG64(29))
    hits = 0
    for _ in range(199):
        trial = (
            rng.permutation(counts[:8]).tolist() + rng.permutation(counts[8:]).tolist()
        )
        hits += _maximum(trial) >= 9
    assert test.seed == 29 and test.p_value == (hits + 1) / 200
    assert test.null_model.parameters["exceedances"] == hits
    assert (
        result.counts_hash
        != seasonal_location_set(counts[::-1], ["constant"] * 20, **args).counts_hash
    )
    json.dumps(result.to_dict(), allow_nan=False)


def test_preflight_all_locations_before_first_permutation(monkeypatch):
    def forbidden(*args):
        pytest.fail("started reference before budgeting all hypotheses")

    monkeypatch.setattr(temporal, "_reference", forbidden)
    with pytest.raises(ContractError, match="work_limit"):
        seasonal_location_set(
            [2] * 8, ["s"] * 8, method="monte_carlo", draws=20, max_work=8 * 6 * 20 - 1
        )
    with pytest.raises(ContractError, match="exact_limit"):
        seasonal_location_set([2] * 8, ["s"] * 8, method="exact")


@pytest.mark.parametrize("level", [0.0, 1.0, True, float("nan"), -1.0])
def test_invalid_level_and_insufficient_support(level):
    with pytest.raises(ContractError, match="confidence_level"):
        seasonal_location_set([], [], confidence_level=level)
    result = seasonal_location_set([1, 1, 1], ["day"] * 3)
    assert result.status == "insufficient_support"
    assert result.includes_no_change is result.interval_hull is None
    assert result.locations == result.tests == ()
