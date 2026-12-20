"""Tests for coactivity.core.stats_utils."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from coactivity.core import stats_utils
from coactivity.core.stats_utils import (
    adjust_fdr,
    bh_fdr,
    by_fdr,
    sample_circular_shifts,
    stationary_bootstrap_1d,
    stationary_bootstrap_indices,
    validate_fdr_method,
    validate_integer,
)


class TestBhFdr:
    """Tests for Benjamini-Hochberg FDR."""

    def test_empty_array(self) -> None:
        p = np.array([])
        q = bh_fdr(p)
        assert len(q) == 0

    def test_all_nan(self) -> None:
        p = np.array([np.nan, np.nan, np.nan])
        q = bh_fdr(p)
        assert np.all(np.isnan(q))

    def test_single_value(self) -> None:
        p = np.array([0.05])
        q = bh_fdr(p)
        assert q[0] == pytest.approx(0.05)

    def test_monotonicity(self) -> None:
        p = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
        q = bh_fdr(p)
        # q-values should be monotonically non-decreasing when sorted by p
        sorted_idx = np.argsort(p)
        q_sorted = q[sorted_idx]
        for i in range(1, len(q_sorted)):
            assert q_sorted[i] >= q_sorted[i - 1] - 1e-10

    def test_preserves_nan_positions(self) -> None:
        p = np.array([0.01, np.nan, 0.03, np.nan, 0.05])
        q = bh_fdr(p)
        assert np.isnan(q[1])
        assert np.isnan(q[3])
        assert not np.isnan(q[0])
        assert not np.isnan(q[2])
        assert not np.isnan(q[4])

    def test_known_values(self) -> None:
        # 3 p-values: 0.01, 0.04, 0.03
        # Sorted: 0.01, 0.03, 0.04
        # BH: q_i = p_i * m / rank
        # q1 = 0.01 * 3 / 1 = 0.03
        # q2 = 0.03 * 3 / 2 = 0.045
        # q3 = 0.04 * 3 / 3 = 0.04
        # After monotonicity: [0.03, 0.04, 0.04]
        p = np.array([0.01, 0.04, 0.03])
        q = bh_fdr(p)
        assert q[0] == pytest.approx(0.03, rel=1e-6)
        assert q[2] == pytest.approx(0.04, rel=1e-6)  # p=0.03 -> q=0.04
        assert q[1] == pytest.approx(0.04, rel=1e-6)  # p=0.04 -> q=0.04


class TestByFdr:
    """Tests for Benjamini-Yekutieli FDR."""

    def test_empty_array(self) -> None:
        p = np.array([])
        q = by_fdr(p)
        assert len(q) == 0

    def test_all_nan(self) -> None:
        p = np.array([np.nan, np.nan])
        q = by_fdr(p)
        assert np.all(np.isnan(q))

    def test_single_value(self) -> None:
        p = np.array([0.05])
        q = by_fdr(p)
        # c(1) = 1, so q = p * 1 * 1 / 1 = p
        assert q[0] == pytest.approx(0.05)

    def test_more_conservative_than_bh(self) -> None:
        p = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
        q_bh = bh_fdr(p)
        q_by = by_fdr(p)
        # BY is more conservative (larger q-values)
        assert np.all(q_by >= q_bh - 1e-10)

    def test_preserves_nan_positions(self) -> None:
        p = np.array([0.01, np.nan, 0.05])
        q = by_fdr(p)
        assert np.isnan(q[1])
        assert not np.isnan(q[0])
        assert not np.isnan(q[2])


class TestStationaryBootstrapIndices:
    """Tests for stationary bootstrap index generation."""

    def test_length_preserved(self) -> None:
        T = 100
        idx = stationary_bootstrap_indices(T, p=0.1)
        assert len(idx) == T

    def test_indices_in_range(self) -> None:
        T = 50
        idx = stationary_bootstrap_indices(T, p=0.2)
        assert np.all(idx >= 0)
        assert np.all(idx < T)

    def test_empty_series(self) -> None:
        idx = stationary_bootstrap_indices(0, p=0.1)
        assert len(idx) == 0

    def test_single_element(self) -> None:
        idx = stationary_bootstrap_indices(1, p=0.1)
        assert len(idx) == 1
        assert idx[0] == 0

    def test_reproducibility_with_seed(self) -> None:
        T = 100
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        idx1 = stationary_bootstrap_indices(T, p=0.1, rng=rng1)
        idx2 = stationary_bootstrap_indices(T, p=0.1, rng=rng2)
        assert np.array_equal(idx1, idx2)

    def test_different_seeds_different_results(self) -> None:
        T = 100
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(123)
        idx1 = stationary_bootstrap_indices(T, p=0.1, rng=rng1)
        idx2 = stationary_bootstrap_indices(T, p=0.1, rng=rng2)
        assert not np.array_equal(idx1, idx2)


class TestStationaryBootstrap1d:
    """Tests for stationary bootstrap resampling."""

    def test_length_preserved(self) -> None:
        x = np.arange(100, dtype=float)
        y = stationary_bootstrap_1d(x, p=0.1)
        assert len(y) == len(x)

    def test_values_from_original(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = stationary_bootstrap_1d(x, p=0.5)
        # All values in y should be from x
        assert np.all(np.isin(y, x))

    def test_empty_array(self) -> None:
        x = np.array([])
        y = stationary_bootstrap_1d(x, p=0.1)
        assert len(y) == 0

    def test_single_element(self) -> None:
        x = np.array([42.0])
        y = stationary_bootstrap_1d(x, p=0.1)
        assert len(y) == 1
        assert y[0] == 42.0

    def test_reproducibility_with_seed(self) -> None:
        x = np.arange(50, dtype=float)
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        y1 = stationary_bootstrap_1d(x, p=0.1, rng=rng1)
        y2 = stationary_bootstrap_1d(x, p=0.1, rng=rng2)
        assert np.array_equal(y1, y2)


def test_by_adjusted_probabilities_are_bounded_and_nan_preserved():
    p = np.array([0.01, np.nan, 1.0, 1.0])
    q = by_fdr(p)
    np.testing.assert_allclose(q, [0.055, np.nan, 1.0, 1.0], equal_nan=True)


@pytest.mark.parametrize("adjust", [bh_fdr, by_fdr])
@pytest.mark.parametrize(
    "values",
    [
        np.array([[0.1, 0.2]]),
        np.array(0.2),
        np.array([0.1, np.inf]),
        np.array([-np.inf, np.nan]),
        np.array([0.0, -0.01]),
        np.array([np.nextafter(1.0, 2.0)]),
    ],
)
def test_fdr_rejects_invalid_shape_or_range(adjust, values):
    with pytest.raises(ValueError):
        adjust(values)


@pytest.mark.parametrize("adjust", [bh_fdr, by_fdr])
@pytest.mark.parametrize(
    "values",
    [
        np.array([0.1 + 0.0j]),
        np.array(["0.1"]),
        np.array([0.1], dtype=object),
        np.array([True]),
        np.array([np.timedelta64(1, "ns")]),
    ],
)
def test_fdr_rejects_nonnumeric_or_nonreal_types(adjust, values):
    with pytest.raises(TypeError):
        adjust(values)


@pytest.mark.parametrize("value", [None, "", "bh ", "holm", 2, True])
def test_fdr_method_rejects_unsupported_inputs(value):
    with pytest.raises(ValueError, match="fdr_method"):
        validate_fdr_method(value)
    with pytest.raises(ValueError, match="fdr_method"):
        adjust_fdr([], value)


@pytest.mark.parametrize("method, expected", [("bH", 0.027), ("By", 0.0495)])
def test_fdr_finite_family_and_later_rank_crossing(method, expected):
    pvalues = [0.2, 0.018, np.nan, 0.018]
    assert validate_fdr_method(method) == method.lower()
    adjusted = adjust_fdr(pvalues, method)
    assert adjusted[1] == pytest.approx(expected)
    assert adjusted[3] == adjusted[1]
    assert adjusted[1] < 0.05
    assert np.isnan(adjusted[2])
    assert 0.018 > 0.05 / 3


def test_fdr_scales_large_half_precision_families_in_float64():
    pvalues = np.full(70_000, 0.02, dtype=np.float16)
    adjusted = bh_fdr(pvalues)
    assert adjusted.dtype == np.float64
    np.testing.assert_array_equal(adjusted, np.full(pvalues.size, float(pvalues[0])))


@pytest.mark.parametrize("value", [4, np.int32(-2), np.uint64(7)])
def test_validate_integer_preserves_scalar_value(value):
    actual = validate_integer(value, "budget")
    assert type(actual) is int and actual == value


@pytest.mark.parametrize(
    "value",
    [
        True,
        np.bool_(False),
        3.0,
        np.float64(3),
        np.array(3),
        "3",
        None,
        np.timedelta64(3, "ns"),
    ],
)
def test_validate_integer_rejects_coercions(value):
    with pytest.raises(TypeError, match="budget"):
        validate_integer(value, "budget")


def test_validate_integer_enforces_minimum():
    with pytest.raises(ValueError, match="budget"):
        validate_integer(np.int64(-1), "budget", minimum=0)


@pytest.mark.parametrize("length", [1, 5, 6, 2**31 + 1, 2**32, 2**32 + 1])
def test_circular_shifts_match_scalar_stream_and_state_across_chunks(monkeypatch, length):
    seed, draws, chunk_size = 19, 109, 7
    scalar_rng = np.random.default_rng(seed)
    chunked_rng = np.random.default_rng(seed)
    expected_sequence = [int(scalar_rng.integers(0, length)) for _ in range(draws)]
    observed_sequence, chunk_sizes = [], []

    class RecordingGenerator:
        def integers(self, low, high, size, dtype):
            batch = chunked_rng.integers(low, high, size=size, dtype=dtype)
            chunk_sizes.append(size)
            observed_sequence.extend(batch.tolist())
            return batch

    def generator(effective_seed):
        assert effective_seed == seed
        return RecordingGenerator()

    monkeypatch.setattr(stats_utils, "_SHIFT_DRAW_CHUNK_SIZE", chunk_size)
    monkeypatch.setattr(stats_utils.np.random, "default_rng", generator)
    shifts, counts, effective_seed = sample_circular_shifts(length, np.int32(draws), seed)

    assert max(chunk_sizes) == chunk_size and len(chunk_sizes) > 1
    assert effective_seed == seed
    assert shifts.dtype == counts.dtype == np.int64
    assert shifts.tolist() == sorted(set(expected_sequence))
    assert dict(zip(shifts.tolist(), counts.tolist())) == Counter(expected_sequence)
    assert observed_sequence == expected_sequence
    assert chunked_rng.bit_generator.state == scalar_rng.bit_generator.state


def test_generated_seed_replays_all_circular_shifts():
    shifts, counts, seed = sample_circular_shifts(13, 91, None)
    replayed_shifts, replayed_counts, replayed_seed = sample_circular_shifts(13, 91, seed)
    assert type(seed) is int and seed >= 0
    assert seed == replayed_seed
    np.testing.assert_array_equal(shifts, replayed_shifts)
    np.testing.assert_array_equal(counts, replayed_counts)
    assert counts.sum() == 91


def test_circular_shift_validation_and_zero_draws():
    shifts, counts, seed = sample_circular_shifts(3, 0, np.uint64(4))
    assert len(shifts) == len(counts) == 0
    assert type(seed) is int and seed == 4
    with pytest.raises(ValueError, match="length"):
        sample_circular_shifts(0, 10, 4)
    with pytest.raises(ValueError, match="draws"):
        sample_circular_shifts(3, -1, 4)
    with pytest.raises(ValueError, match="random_state"):
        sample_circular_shifts(3, 10, -4)
    with pytest.raises(TypeError, match="random_state"):
        sample_circular_shifts(3, 10, True)
