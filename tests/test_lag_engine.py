from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import rankdata

from coactivity.core import lag


def _direct_scan(row, column, cap):
    candidates = []
    for offset in range(-cap, cap + 1):
        start, stop = max(0, offset), min(len(row), len(row) + offset)
        if stop - start < 3:
            continue
        x, y = row[start:stop], column[start - offset : stop - offset]
        if np.isfinite(x).all() and np.isfinite(y).all() and np.ptp(x) and np.ptp(y):
            candidates.append((offset, np.corrcoef(x, y)[0, 1], len(x)))
    return candidates


@pytest.mark.parametrize("cap", [0, 2, 99])
@pytest.mark.parametrize("ranked", [False, True])
def test_scan_and_weighted_rotations_match_direct_reference(cap, ranked):
    rng = np.random.default_rng(821)
    values = rng.normal(size=(12, 4))
    values[:, 3] = 1 / 3
    if ranked:
        values = rankdata(values, axis=0, method="average")
    draws = np.concatenate(([0, 0, 0], rng.integers(0, len(values), size=21)))
    shifts, multiplicities = np.unique(draws, return_counts=True)
    observed = lag.scan_lags(values, cap)
    counts, execution = lag.permutation_counts(
        np.asfortranarray(values),
        cap,
        observed.statistic,
        shifts,
        multiplicities,
        batch_size=3,
    )

    assert execution == {"backend": "serial", "workers": 1}
    assert counts.dtype == np.int64
    np.testing.assert_array_equal(counts, counts.T)
    np.testing.assert_array_equal(np.diag(counts), 0)
    np.testing.assert_array_equal(np.diag(observed.correlation), 0)
    np.testing.assert_array_equal(np.diag(observed.lag_steps), 0)
    np.testing.assert_array_equal(observed.lag_steps, -observed.lag_steps.T)
    for row, column in zip(*np.triu_indices(values.shape[1], k=1)):
        candidates = _direct_scan(values[:, row], values[:, column], cap)
        if not candidates:
            assert np.isnan(observed.statistic[row, column])
            assert np.isnan(observed.lag_steps[row, column])
            assert counts[row, column] == 0
            continue
        expected_max = max(abs(r) for _, r, _ in candidates)
        near = [item for item in candidates if expected_max - abs(item[1]) <= 1e-12]
        closest = min(abs(offset) for offset, _, _ in near)
        best = [item for item in near if abs(item[0]) == closest]
        assert observed.statistic[row, column] == pytest.approx(expected_max, abs=1e-12)
        if len(best) == 1:
            offset, correlation, support = best[0]
            assert observed.correlation[row, column] == pytest.approx(
                correlation, abs=1e-12
            )
            assert observed.lag_steps[row, column] == offset
            assert observed.support[row, column] == support
        else:
            assert np.isnan(observed.lag_steps[row, column])
            assert np.isnan(observed.support[row, column])

        exceedances = 0
        for shift in draws:
            surrogate = _direct_scan(
                values[:, row], np.roll(values[:, column], shift), cap
            )
            surrogate_max = max((abs(r) for _, r, _ in surrogate), default=-np.inf)
            exceedances += expected_max - surrogate_max <= 1e-12
        assert counts[row, column] == exceedances


@pytest.mark.parametrize(
    "row,column,expected",
    [
        ([0, 0, 1, 1], [0, 1, 1, 0], np.nan),
        ([0, 0, 1, 0, 0], [0, 1, 0, 1, 0], 1 / np.sqrt(3)),
    ],
)
def test_ambiguous_directions_preserve_raw_statistic(row, column, expected):
    values = np.column_stack((row, column))
    for ordered in (values, values[:, ::-1]):
        observed = lag.scan_lags(ordered, 1)
        assert observed.statistic[0, 1] == pytest.approx(
            abs(expected) if np.isfinite(expected) else 1.0
        )
        np.testing.assert_allclose(observed.correlation[0, 1], expected)
        assert np.isnan(observed.lag_steps[0, 1])
        assert np.isnan(observed.support[0, 1])
        assert observed.reference_support[0, 1] == len(row) - 1
        counts, _ = lag.permutation_counts(
            ordered, 1, observed.statistic, np.array([0]), np.array([3])
        )
        assert counts[0, 1] == 3


def test_identical_alternating_columns_prefer_zero_lag():
    signal = np.tile([0.0, 1.0], 4)
    observed = lag.scan_lags(np.column_stack((signal, signal)), 2)
    assert observed.correlation[0, 1] == pytest.approx(1.0)
    assert observed.lag_steps[0, 1] == 0
    assert observed.support[0, 1] == len(signal)


def test_complete_lag_slice_survives_a_fringe_gap_and_mirrors_direction():
    values = np.column_stack(([np.nan, 1, 0, 0, 1], [1, 0, 0, 1, 0]))
    observed = lag.scan_lags(values, 1)
    reordered = lag.scan_lags(values[:, ::-1], 1)
    assert observed.correlation[0, 1] == pytest.approx(1.0)
    assert observed.lag_steps[0, 1] == 1
    assert reordered.lag_steps[0, 1] == -1
    assert observed.support[0, 1] == reordered.support[0, 1] == 4
    values[2, 0] = np.nan
    assert np.isnan(lag.scan_lags(values, 1).statistic[0, 1])
    assert np.isnan(lag.scan_lags(values[:2], 99).statistic[0, 1])


@pytest.mark.parametrize(
    "zero,reported_lag,reference_count",
    [(0.8, 0, 11), (0.8 - 0.5e-12, 0, 8), (0.8 - 2e-12, -3, 8)],
)
def test_raw_winner_support_is_independent_of_diagnostic_tolerance(
    monkeypatch, zero, reported_lag, reference_count
):
    def candidates(*_):
        yield 3, np.array([0.1]), np.array([-0.8]), np.array([0.8])
        yield 0, np.array([zero]), None, np.array([zero])

    monkeypatch.setattr(lag, "_lagged_correlations", candidates)
    observed = lag.scan_lags(np.zeros((11, 2)), 3)
    assert observed.statistic[0, 1] == 0.8
    assert observed.lag_steps[0, 1] == reported_lag
    assert observed.support[0, 1] == 11 - abs(reported_lag)
    assert observed.reference_support[0, 1] == reference_count


@pytest.mark.parametrize("scale", [1e-150, 1e150, 1e308, np.nextafter(0.0, 1.0)])
def test_normalization_preserves_extreme_finite_scores_and_fractional_constants(scale):
    signal = np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 1.0], [0.0, 1.0]])
    values = np.column_stack((signal * scale, np.full(len(signal), 1 / 3)))
    observed = lag.scan_lags(values, 0)
    assert observed.correlation[0, 1] == pytest.approx(np.corrcoef(signal.T)[0, 1])
    assert np.isnan(observed.statistic[0, 2])


@pytest.mark.parametrize("difference,expected", [(0.5e-12, 7), (2e-12, 3)])
def test_permutation_comparison_has_narrow_absolute_tolerance(difference, expected):
    values = np.column_stack(([1.0, 4.0, 3.0, 2.0, 5.0], [4.0, 1.0, 2.0, 2.0, 3.0]))
    surrogate = np.corrcoef(values[:, 0], np.roll(values[:, 1], 1))[0, 1]
    cutoff = abs(surrogate) + difference
    observed = np.array([[np.nan, cutoff], [cutoff, np.nan]])
    counts, _ = lag.permutation_counts(
        values, 0, observed, np.array([0, 1]), np.array([3, 4])
    )
    assert counts[0, 1] == expected


@pytest.mark.parametrize("failure", [None, "broken", "submission"])
def test_bounded_futures_and_replay_after_a_completed_batch(monkeypatch, failure):
    values = np.random.default_rng(761).normal(size=(8, 3))
    observed = lag.scan_lags(values, 1).statistic
    shifts, multiplicities = np.arange(8), np.arange(3, 11)
    serial, _ = lag.permutation_counts(values, 1, observed, shifts, multiplicities)
    active = set()
    maximum_pending = 0
    completed = 0
    started = 0
    closed = False

    class BatchFuture(Future):
        def result(self, timeout=None):
            nonlocal completed
            active.remove(self)
            result = super().result(timeout)
            completed += 1
            return result

    class TrackingPool:
        def __init__(self, *, max_workers, initializer, initargs):
            assert max_workers == 2
            assert initializer is lag._init_worker
            self.prepared = initargs[0]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            nonlocal closed
            closed = True
            active.clear()

        def submit(self, worker, batch_shifts, batch_multiplicities):
            nonlocal started, maximum_pending
            assert worker is lag._worker_batch
            if failure == "submission" and started == 4:
                raise OSError("Process submission failed")
            future = BatchFuture()
            future.batch_index = started
            if failure == "broken" and started == 1:
                future.set_exception(BrokenProcessPool("Worker stopped"))
            else:
                increment = lag._batch_counts(
                    self.prepared, batch_shifts, batch_multiplicities
                )
                future.set_result((increment, 999))
            active.add(future)
            maximum_pending = max(maximum_pending, len(active))
            started += 1
            return future

    def complete_one(pending, *, return_when):
        assert return_when == FIRST_COMPLETED
        assert pending == active
        future = min(pending, key=lambda item: item.batch_index)
        return {future}, pending - {future}

    monkeypatch.setattr(lag, "ProcessPoolExecutor", TrackingPool)
    monkeypatch.setattr(lag, "wait", complete_one)
    arguments = (values, 1, observed, shifts, multiplicities)
    if failure:
        with pytest.warns(
            RuntimeWarning, match="Replaying the same draws serially"
        ) as seen:
            counts, execution = lag.permutation_counts(
                *arguments, n_jobs=2, batch_size=1
            )
        assert len(seen) == 1
        assert completed == 1
        assert execution == {"backend": "serial", "workers": 1}
    else:
        counts, execution = lag.permutation_counts(*arguments, n_jobs=2, batch_size=1)
        assert completed == len(shifts)
        assert execution == {"backend": "process_pool", "workers": 1}
    np.testing.assert_array_equal(counts, serial)
    assert closed
    assert maximum_pending == 4


def test_pool_startup_failure_replays_without_mutating_inputs(monkeypatch):
    values = np.random.default_rng(33).normal(size=(7, 2))
    observed = lag.scan_lags(values, 0).statistic
    shifts, multiplicities = np.arange(3), np.array([2, 3, 1])
    arguments = (values, 0, observed, shifts, multiplicities)
    serial, _ = lag.permutation_counts(*arguments)

    def unavailable(**_):
        raise PermissionError("Process startup failed")

    monkeypatch.setattr(lag, "ProcessPoolExecutor", unavailable)
    with pytest.warns(RuntimeWarning, match="PermissionError") as seen:
        counts, execution = lag.permutation_counts(*arguments, n_jobs=2, batch_size=1)
    assert len(seen) == 1
    assert execution == {"backend": "serial", "workers": 1}
    assert values.flags.writeable and observed.flags.writeable
    np.testing.assert_array_equal(counts, serial)


@pytest.mark.parametrize("context", ["default", "spawn"])
def test_seeded_pool_parity_in_a_guarded_subprocess(context):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "tests.lag_spawn_helper", context],
        cwd=root,
        env={
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
