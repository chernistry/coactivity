"""Lagged Pearson scans and their circular-shift reference distribution."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from itertools import islice

import numpy as np

_TIE_TOLERANCE = 1e-12
_MIN_NORMAL = np.finfo(np.float64).tiny


@dataclass(frozen=True)
class LagScan:
    """Pairwise raw maxima and signed diagnostics with alignment sample sizes.

    Reference support is the largest overlap among exact raw winners.
    """

    statistic: np.ndarray
    correlation: np.ndarray
    lag_steps: np.ndarray
    support: np.ndarray
    reference_support: np.ndarray


def _normalized_columns(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Shift before centering to preserve small differences at large offsets.
    with np.errstate(invalid="ignore", over="ignore"):
        centered = values - values[0]
        centered -= centered.mean(axis=0)
    finite = np.isfinite(centered).all(axis=0)
    scale = np.max(np.abs(centered), axis=0)

    # Rescale extreme finite columns before centering if the usual subtraction
    # overflows or leaves subnormal variation.
    unstable = np.flatnonzero(~finite | ((scale > 0) & (scale < _MIN_NORMAL)))
    if unstable.size:
        columns = unstable[np.isfinite(values[:, unstable]).all(axis=0)]
        if columns.size:
            source = values[:, columns]
            exponent = np.frexp(np.max(np.abs(source), axis=0))[1]
            with np.errstate(under="ignore"):
                scaled = np.ldexp(source, -exponent)
            shifted = scaled - scaled[0]
            shifted -= shifted.mean(axis=0)
            centered[:, columns] = shifted
            scale[columns] = np.max(np.abs(shifted), axis=0)
            finite[columns] = True

    valid = finite & (scale > 0)
    normalized = np.zeros_like(centered)
    np.divide(centered, scale, out=normalized, where=valid)
    norm = np.sqrt(np.einsum("ij,ij->j", normalized, normalized))
    np.divide(normalized, norm, out=normalized, where=valid)
    return normalized, valid


def _pairwise_pearson(rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    normalized_rows, valid_rows = _normalized_columns(rows)
    if columns is rows:
        normalized_columns, valid_columns = normalized_rows, valid_rows
    else:
        normalized_columns, valid_columns = _normalized_columns(columns)
    correlation = np.clip(normalized_rows.T @ normalized_columns, -1.0, 1.0)
    correlation[~valid_rows, :] = np.nan
    correlation[:, ~valid_columns] = np.nan
    return correlation


def _lagged_correlations(
    rows: np.ndarray,
    columns: np.ndarray,
    max_lag_steps: int,
    pairs: tuple[np.ndarray, np.ndarray],
) -> Iterator[tuple[int, np.ndarray, np.ndarray | None, np.ndarray]]:
    """Yield both directions and their maximum magnitude at each lag size."""
    length = rows.shape[0]
    if length < 3:
        return
    for lag in range(min(max_lag_steps, length - 3), 0, -1):
        positive = _pairwise_pearson(rows[lag:], columns[:-lag])
        if rows is columns:
            negative = positive.T
        else:
            negative = _pairwise_pearson(rows[:-lag], columns[lag:])
        forward, backward = positive[pairs], negative[pairs]
        yield lag, forward, backward, np.fmax(np.abs(forward), np.abs(backward))
    zero_lag = _pairwise_pearson(rows, columns)[pairs]
    yield 0, zero_lag, None, np.abs(zero_lag)


def scan_lags(arr: np.ndarray, max_lag_steps: int) -> LagScan:
    """Scan complete aligned slices of at least three bins.

    Positive lag means the row series follows the column series. Use the
    smallest lag magnitude within 1e-12 of the raw maximum for diagnostics.
    If both directions at that lag qualify, lag and support are undefined.
    Callers can supply full-column midranks to scan lagged Spearman scores.
    """
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    length, n = arr.shape
    pairs = np.triu_indices(n, k=1)
    size = pairs[0].size
    raw_max = np.full(size, np.nan)
    signed = np.full_like(raw_max, np.nan)
    lag_steps = np.full_like(raw_max, np.nan)
    support = np.full_like(raw_max, np.nan)
    reference_support = np.full_like(raw_max, np.nan)

    # Smaller lags are visited later. If a new maximum makes an earlier
    # diagnostic fall outside the tolerance, the new lag replaces it anyway.
    for lag, positive, negative, magnitude in _lagged_correlations(
        arr, arr, max_lag_steps, pairs
    ):
        overlap = length - lag
        raw_winner = np.isfinite(magnitude) & (
            np.isnan(raw_max) | (magnitude >= raw_max)
        )
        reference_support[raw_winner] = overlap
        np.fmax(raw_max, magnitude, out=raw_max)

        near_positive = (raw_max - np.abs(positive)) <= _TIE_TOLERANCE
        signed[near_positive] = positive[near_positive]
        lag_steps[near_positive] = lag
        support[near_positive] = overlap
        if negative is not None:
            near_negative = (raw_max - np.abs(negative)) <= _TIE_TOLERANCE
            ambiguous = near_positive & near_negative
            choose_negative = near_negative & (
                ~near_positive | (np.abs(negative) > np.abs(positive))
            )
            signed[choose_negative] = negative[choose_negative]
            signed[ambiguous & (np.sign(positive) != np.sign(negative))] = np.nan
            lag_steps[near_negative] = -lag
            lag_steps[ambiguous] = np.nan
            support[near_negative] = overlap
            support[ambiguous] = np.nan

    statistic = np.full((n, n), np.nan)
    correlation = np.zeros_like(statistic)
    lags = np.zeros_like(statistic)
    counts = np.full_like(statistic, np.nan)
    reference_counts = np.full_like(statistic, np.nan)
    reverse = pairs[::-1]
    statistic[pairs] = statistic[reverse] = raw_max
    correlation[pairs] = correlation[reverse] = signed
    lags[pairs], lags[reverse] = lag_steps, -lag_steps
    counts[pairs] = counts[reverse] = support
    reference_counts[pairs] = reference_counts[reverse] = reference_support
    return LagScan(statistic, correlation, lags, counts, reference_counts)


@dataclass(frozen=True)
class _PermutationInput:
    arr: np.ndarray
    max_lag_steps: int
    pairs: tuple[np.ndarray, np.ndarray]
    observed: np.ndarray


_worker_input: _PermutationInput | None = None


def _init_worker(prepared: _PermutationInput) -> None:
    global _worker_input
    prepared.arr.setflags(write=False)
    prepared.observed.setflags(write=False)
    _worker_input = prepared


def _batch_counts(
    prepared: _PermutationInput, shifts: np.ndarray, multiplicities: np.ndarray
) -> np.ndarray:
    counts = np.zeros(prepared.observed.shape, dtype=np.int64)
    for shift, multiplicity in zip(shifts, multiplicities):
        if shift == 0:
            counts += multiplicity
            continue
        shifted = np.roll(prepared.arr, int(shift), axis=0)
        best = np.full(prepared.observed.shape, np.nan)
        for _, _, _, magnitude in _lagged_correlations(
            prepared.arr, shifted, prepared.max_lag_steps, prepared.pairs
        ):
            np.fmax(best, magnitude, out=best)
        exceeded = np.isfinite(best) & ((prepared.observed - best) <= _TIE_TOLERANCE)
        counts[exceeded] += multiplicity
    return counts


def _worker_batch(
    shifts: np.ndarray, multiplicities: np.ndarray
) -> tuple[np.ndarray, int]:
    if _worker_input is None:
        raise RuntimeError("Lag permutation worker has no prepared input")
    return _batch_counts(_worker_input, shifts, multiplicities), os.getpid()


def _batches(
    shifts: np.ndarray, multiplicities: np.ndarray, batch_size: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for start in range(0, len(shifts), batch_size):
        stop = start + batch_size
        yield shifts[start:stop], multiplicities[start:stop]


class _PoolUnavailable(RuntimeError):
    """A process pool could not be started or submitted to."""


def _parallel_counts(
    prepared: _PermutationInput,
    batches: Iterator[tuple[np.ndarray, np.ndarray]],
    workers: int,
) -> tuple[np.ndarray, int]:
    try:
        executor = ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(prepared,)
        )
    except (OSError, RuntimeError) as error:
        raise _PoolUnavailable from error

    def submit_batch(batch: tuple[np.ndarray, np.ndarray]) -> Future:
        try:
            return executor.submit(_worker_batch, *batch)
        except (OSError, RuntimeError) as error:
            raise _PoolUnavailable from error

    counts = np.zeros(prepared.observed.shape, dtype=np.int64)
    pids = set()
    with executor:
        pending = {submit_batch(batch) for batch in islice(batches, 2 * workers)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            completed = len(done)
            while done:
                batch_counts, pid = done.pop().result()
                counts += batch_counts
                pids.add(pid)
                del batch_counts
            pending.update(submit_batch(batch) for batch in islice(batches, completed))
    return counts, len(pids)


def permutation_counts(
    arr: np.ndarray,
    max_lag_steps: int,
    observed: np.ndarray,
    shifts: np.ndarray,
    multiplicities: np.ndarray,
    *,
    n_jobs: int = 1,
    batch_size: int = 16,
) -> tuple[np.ndarray, dict[str, str | int]]:
    """Count inclusive max-|r| exceedances for finite upper-triangle pairs.

    The later input column rotates, and each shift carries its sampled
    multiplicity. Comparisons allow an absolute tolerance of 1e-12, and
    identity shifts always count. Execution metadata records the backend
    and the number of processes that contributed batches to the result.
    """
    arr = np.ascontiguousarray(arr, dtype=np.float64).view()
    arr.setflags(write=False)
    n = arr.shape[1]
    row, column = np.triu_indices(n, k=1)
    finite = np.isfinite(observed[row, column])
    pairs = (row[finite], column[finite])
    observed_values = np.ascontiguousarray(observed[pairs], dtype=np.float64)
    observed_values.setflags(write=False)
    prepared = _PermutationInput(arr, max_lag_steps, pairs, observed_values)

    square = np.zeros((n, n), dtype=np.int64)
    if not observed_values.size or not len(shifts):
        return square, {"backend": "serial", "workers": 0}

    workers = min(n_jobs, (len(shifts) + batch_size - 1) // batch_size)
    if workers > 1:
        try:
            counts, participating = _parallel_counts(
                prepared, _batches(shifts, multiplicities, batch_size), workers
            )
        except (BrokenProcessPool, _PoolUnavailable) as error:
            cause = error.__cause__ if isinstance(error, _PoolUnavailable) else error
            warnings.warn(
                f"Parallel lag permutations failed ({type(cause).__name__}). "
                "Replaying the same draws serially.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            square[pairs] = square[pairs[::-1]] = counts
            return square, {"backend": "process_pool", "workers": participating}

    counts = np.zeros(observed_values.shape, dtype=np.int64)
    for batch in _batches(shifts, multiplicities, batch_size):
        counts += _batch_counts(prepared, *batch)
    square[pairs] = square[pairs[::-1]] = counts
    return square, {"backend": "serial", "workers": 1}
