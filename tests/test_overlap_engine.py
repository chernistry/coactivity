"""Independent oracles for binary overlap and circular Jaccard counts."""
from __future__ import annotations

from itertools import combinations
from math import sqrt

import numpy as np
import pytest

from coactivity.core.overlap import (
    binary_counts,
    jaccard_permutation_counts,
    overlap_score,
)
from coactivity.core.stats_utils import adjust_fdr, sample_circular_shifts


def _joint_table(values, i, j):
    table = np.zeros((2, 2), dtype=int)
    for a, b in zip(values[:, i], values[:, j]):
        if np.isfinite(a) and np.isfinite(b):
            table[int(a != 0), int(b != 0)] += 1
    return table


def _scalar_scores(table):
    d, c, b, a = map(int, table.ravel())
    n = a + b + c + d
    if n == 0:
        return dict.fromkeys(("jaccard", "mcc", "kappa", "ochiai", "overlap"), np.nan)
    # Compute kappa directly with expected disagreement, on the count scale.
    disagreement = (a + b) * (b + d) + (a + c) * (c + d)
    return {
        "jaccard": a / (a + b + c) if a + b + c else 0.0,
        "mcc": (a * d - b * c)
        / (sqrt((a + b) * (a + c) * (b + d) * (c + d)) or 1.0),
        "kappa": 1 - n * (b + c) / disagreement if disagreement else 0.0,
        "ochiai": a / (sqrt((a + b) * (a + c)) or 1.0),
        "overlap": a / (min(a + b, a + c) or 1),
    }


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("with_gaps", [False, True])
def test_joint_counts_and_scores_match_scalar_tables(order, with_gaps):
    values = np.array(
        [
            [2.0, 0.0, np.nan, -1.0, 0.0, 0.0],
            [1.0, np.nan, -3.0, 0.0, 1.0, 0.0],
            [np.nan, 0.0, np.nan, np.nan, np.nan, np.nan],
            [np.nan, np.nan, 7.0, np.nan, np.nan, np.nan],
            [np.nan] * 6,
            [0.0] * 6,
            [1.0] * 6,
        ]
    ).T
    values = np.array(values, order=order)
    if not with_gaps:
        np.nan_to_num(values, copy=False)
    original = values.copy()
    counts = binary_counts(values)
    scores = {
        metric: overlap_score(counts, metric)
        for metric in ("jaccard", "mcc", "kappa", "ochiai", "overlap")
    }
    for i in range(values.shape[1]):
        for j in range(values.shape[1]):
            table = _joint_table(values, i, j)
            assert counts.intersection[i, j] == table[1, 1]
            assert counts.active_row[i, j] == table[1, :].sum()
            assert counts.active_column[i, j] == table[:, 1].sum()
            assert counts.support[i, j] == table.sum()
            for metric, expected in _scalar_scores(table).items():
                np.testing.assert_allclose(scores[metric][i, j], expected, atol=1e-14)
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
def test_zero_length_or_empty_account_space(shape):
    values = np.empty(shape)
    counts = binary_counts(values)
    assert counts.support.shape == (shape[1], shape[1])
    assert np.isnan(overlap_score(counts, "jaccard")).all()
    exceedances, eligible = jaccard_permutation_counts(values, [], [])
    assert exceedances.size == shape[1] * (shape[1] - 1) // 2
    assert not exceedances.any()
    assert not eligible.any()


def _scalar_permutation(values, draws):
    """Compute the original Jaccard ratios for each draw and unordered pair."""
    counts, tested = [], []
    for i, j in combinations(range(values.shape[1]), 2):
        a, b = values[:, i], values[:, j]
        if np.isnan(a).any() or np.isnan(b).any() or not (a.any() or b.any()):
            counts.append(0)
            tested.append(False)
            continue
        a, b = a != 0, b != 0
        observed = np.count_nonzero(a & b) / np.count_nonzero(a | b)
        exceedances = 0
        for shift in draws:
            rolled = np.roll(a, shift)
            ratio = np.count_nonzero(rolled & b) / np.count_nonzero(rolled | b)
            exceedances += ratio >= observed
        counts.append(exceedances)
        tested.append(True)
    return np.asarray(counts), np.asarray(tested)


def _scalar_fdr(pvalues, method):
    ordered = sorted(np.flatnonzero(np.isfinite(pvalues)), key=pvalues.__getitem__)
    m = float(len(ordered))
    factor = np.sum(1.0 / np.arange(1.0, m + 1)) if method == "by" else 1.0
    adjusted = [
        pvalues[index] * m * factor / rank
        for rank, index in enumerate(ordered, start=1)
    ]
    result = np.full_like(pvalues, np.nan)
    for rank, index in enumerate(ordered):
        result[index] = min(1.0, *adjusted[rank:])
    return result


@pytest.mark.parametrize("length", [5, 6])
def test_explicit_weighted_row_shifts_and_gap_exclusion(length):
    values = np.zeros((length, 6))
    values[0, 0] = -3.0
    values[:2, 3] = 2.0
    values[0, 1] = np.nan
    values[-1, 5] = np.nan
    shifts = [0, 1, 2, length - 1]
    weights = [1, 2, 1, 1]
    draws = [0, 1, 1, length - 1, 2]
    expected_counts, expected_eligible = _scalar_permutation(values, draws)
    counts, eligible = jaccard_permutation_counts(values, shifts, weights)

    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(eligible, expected_eligible)
    pairs = list(combinations(range(values.shape[1]), 2))
    index = pairs.index((0, 3))
    assert (counts[index] + 1) / (len(draws) + 1) == 4 / 6
    assert counts[pairs.index((0, 2))] == len(draws)
    assert not eligible[pairs.index((2, 4))]


@pytest.mark.parametrize("length", [11, 12])
@pytest.mark.parametrize("method", ["bh", "by"])
def test_complete_seeded_p_and_q_match_scalar_oracle_bitwise(length, method):
    values = np.zeros((length, 7), order="F")
    values[::2, 0] = 1
    values[1::2, 1] = -2
    values[[0, 1, 6], 2] = 3
    values[[0, 3], 4] = 1
    values[:, 6] = 1
    budget, seed = 193, 29
    rng = np.random.default_rng(seed)
    draws = [int(rng.integers(0, length)) for _ in range(budget)]
    expected_counts, expected_eligible = _scalar_permutation(values, draws)
    expected_p = np.full(expected_eligible.size, np.nan)
    expected_p[expected_eligible] = (expected_counts[expected_eligible] + 1) / (
        budget + 1
    )

    shifts, weights, _ = sample_circular_shifts(length, budget, seed)
    counts, eligible = jaccard_permutation_counts(values, shifts, weights)
    p = np.full(eligible.size, np.nan)
    p[eligible] = (counts[eligible] + 1.0) / float(budget + 1)

    assert len(shifts) < len(draws) and shifts[0] == 0
    np.testing.assert_array_equal(eligible, expected_eligible)
    np.testing.assert_array_equal(counts, expected_counts)
    assert p.tobytes() == expected_p.tobytes()
    assert adjust_fdr(p, method).tobytes() == _scalar_fdr(expected_p, method).tobytes()


@pytest.mark.parametrize("values", [np.array([1.0]), np.array([[np.inf, 0.0]])])
def test_invalid_values_raise(values):
    with pytest.raises(ValueError):
        binary_counts(values)
    with pytest.raises(ValueError):
        jaccard_permutation_counts(values, [0], [1])


def test_weighted_shifts_must_have_aligned_positive_integer_counts():
    values = np.ones((5, 2))
    with pytest.raises(ValueError, match="aligned"):
        jaccard_permutation_counts(values, [0, 1], [1])
    with pytest.raises(ValueError, match="shifts"):
        jaccard_permutation_counts(values, [5], [1])
    with pytest.raises(ValueError, match="positive"):
        jaccard_permutation_counts(values, [0], [0])
    with pytest.raises(TypeError, match="integers"):
        jaccard_permutation_counts(values, [0], [1.5])
