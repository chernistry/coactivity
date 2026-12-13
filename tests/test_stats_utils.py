"""Tests for coactivity.core.stats_utils."""
from __future__ import annotations

import numpy as np
import pytest

from coactivity.core.stats_utils import (
    bh_fdr,
    by_fdr,
    stationary_bootstrap_1d,
    stationary_bootstrap_indices,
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
