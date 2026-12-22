"""Jointly usable binary overlap statistics and circular permutation counts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class BinaryCounts:
    """Pairwise counts over positions where both series are available."""

    intersection: np.ndarray
    active_row: np.ndarray
    active_column: np.ndarray
    support: np.ndarray


def _validated_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("values must be a two-dimensional time-by-series array")
    if values.dtype.kind not in "biuf":
        raise TypeError("values must be real numeric or boolean")
    if np.isinf(values).any():
        raise ValueError("values must be finite or NaN")

    return values


def _binary_activity(values: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
    values = _validated_values(values)
    missing = np.isnan(values)
    active = np.asarray(values != 0, dtype=np.float64, order="C")
    if not missing.any():
        return active, None
    active[missing] = 0.0
    return active, ~missing


def binary_counts(values: np.ndarray) -> BinaryCounts:
    """Count intersections, active margins, and jointly usable bins."""
    active, usable = _binary_activity(values)
    intersection = active.T @ active
    if usable is None:
        active_row = np.broadcast_to(active.sum(axis=0)[:, None], intersection.shape)
        support = np.broadcast_to(float(active.shape[0]), intersection.shape)
    else:
        mask = np.asarray(usable, dtype=np.float64, order="C")
        active_row = active.T @ mask
        support = mask.T @ mask
    return BinaryCounts(intersection, active_row, active_row.T, support)


def overlap_score(counts: BinaryCounts, metric: str) -> np.ndarray:
    """Compute an overlap metric, using NaN when joint support is zero."""
    intersection = counts.intersection
    row, column, support = counts.active_row, counts.active_column, counts.support
    numerator = intersection
    if metric == "jaccard":
        denominator = row + column - intersection
    elif metric == "ochiai":
        denominator = np.sqrt(row * column)
    elif metric == "overlap":
        denominator = np.minimum(row, column)
    elif metric == "mcc":
        both_idle = support - (row + column) + intersection
        row_only = row - intersection
        column_only = column - intersection
        numerator = intersection * both_idle - row_only * column_only
        denominator = np.sqrt((row * column) * ((support - row) * (support - column)))
    elif metric == "kappa":
        # Use a safe divisor for unsupported pairs, which become NaN below.
        divisor = np.maximum(support, 1.0)
        both_idle = support - (row + column) + intersection
        observed = (intersection + both_idle) / divisor
        expected = (row / divisor) * (column / divisor) + (
            (support - row) / divisor
        ) * ((support - column) / divisor)
        numerator = observed - expected
        denominator = 1.0 - expected
        denominator = np.where(denominator >= 1e-12, denominator, 0.0)
    else:
        raise ValueError(f"unknown overlap metric {metric!r}")

    score = np.zeros_like(intersection)
    np.divide(numerator, denominator, out=score, where=denominator > 0)
    if metric == "mcc":
        np.clip(score, -1.0, 1.0, out=score)
    score[support == 0] = np.nan
    return score


def jaccard_permutation_counts(
    values: np.ndarray, shifts: np.ndarray, multiplicities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return weighted exceedances and eligibility in upper-triangle order.

    Every shift rolls the row series. For complete series, Jaccard increases
    with the intersection count because both active margins stay fixed.
    Float64 GEMM counts binary intersections exactly up to 2**53 bins.
    Unavailable pairs have zero counts and false eligibility.
    """
    active, usable = _binary_activity(values)
    length, n_series = active.shape
    shifts, multiplicities, draws = _validated_shifts(length, shifts, multiplicities)

    row, column = np.triu_indices(n_series, k=1)
    complete_pairs = np.ones(row.size, dtype=bool)
    if usable is not None:
        complete = usable.all(axis=0)
        complete_pairs = complete[row] & complete[column]
        active = np.ascontiguousarray(active[:, complete])
        row, column = np.triu_indices(active.shape[1], k=1)

    has_activity = active.any(axis=0)
    eligible_complete = has_activity[row] | has_activity[column]
    eligible = np.zeros_like(complete_pairs)
    eligible[complete_pairs] = eligible_complete
    counts = np.zeros(eligible.size, dtype=np.int64)
    if not eligible.any() or draws == 0:
        return counts, eligible

    row, column = row[eligible_complete], column[eligible_complete]
    intersections = active.T @ active
    observed = intersections[row, column]
    positive = observed > 0
    # With zero observed intersection every shift exceeds or ties it.
    eligible_idx = np.flatnonzero(eligible)
    counts[eligible_idx[~positive]] = draws
    if not positive.any():
        return counts, eligible

    row, column = row[positive], column[positive]
    observed = observed[positive]
    exceedances = np.zeros(observed.size, dtype=np.int64)
    rolled = np.empty_like(active)
    for shift, multiplicity in zip(shifts, multiplicities):
        shift = int(shift)
        weight = int(multiplicity)
        if shift == 0:
            exceedances += weight
            continue
        rolled[:shift] = active[-shift:]
        rolled[shift:] = active[:-shift]
        np.matmul(rolled.T, active, out=intersections)
        exceedances += (intersections[row, column] >= observed) * weight
    counts[eligible_idx[positive]] = exceedances
    return counts, eligible


def _validated_shifts(length: int, shifts: np.ndarray, multiplicities: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    shifts = np.asarray(shifts)
    multiplicities = np.asarray(multiplicities)
    if shifts.ndim != 1 or shifts.shape != multiplicities.shape:
        raise ValueError("shifts and multiplicities must be aligned vectors")
    if shifts.size:
        if shifts.dtype.kind not in "iu" or multiplicities.dtype.kind not in "iu":
            raise TypeError("shifts and multiplicities must be integers")
        if np.any((shifts < 0) | (shifts >= length)):
            raise ValueError("shifts must be in [0, length)")
        if np.any(multiplicities <= 0):
            raise ValueError("multiplicities must be positive")
    draws = sum(map(int, multiplicities))
    if draws > np.iinfo(np.int64).max:
        raise OverflowError("total multiplicity exceeds the int64 count range")
    return shifts, multiplicities, draws
