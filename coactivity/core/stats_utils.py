"""Statistical utilities for co-activity analysis.

Provides FDR correction, circular shifts, and bootstrap helpers.
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

import numpy as np

_SHIFT_DRAW_CHUNK_SIZE = 65_536


def validate_fdr_method(method: str) -> str:
    """Return the lowercase name of the requested FDR adjustment."""
    normalized = method.lower() if isinstance(method, str) else None
    if normalized not in ("bh", "by"):
        raise ValueError("fdr_method must be 'bh' or 'by'")
    return normalized


def adjust_fdr(pvalues: np.ndarray, method: str) -> np.ndarray:
    """Adjust a one-dimensional probability vector, preserving NaN positions."""
    method = validate_fdr_method(method)
    p = np.asarray(pvalues)
    if p.ndim != 1:
        raise ValueError("pvalues must be one-dimensional")
    if p.dtype.kind not in "iuf":
        raise TypeError("pvalues must be real numeric probabilities")
    # Comparisons leave NaNs alone and also reject both signs of infinity.
    if np.any((p < 0) | (p > 1)):
        raise ValueError("pvalues must be in [0, 1] or NaN")

    idx = np.flatnonzero(~np.isnan(p))
    out = np.full(p.shape, np.nan, dtype=np.float64)
    if idx.size == 0:
        return out

    ordered_idx = idx[np.argsort(p[idx])]
    m = float(idx.size)
    ranked = p[ordered_idx].astype(np.result_type(p.dtype, np.float64), copy=False)
    scaled = ranked * m
    if method == "by":
        harmonic = np.sum(1.0 / np.arange(1.0, m + 1.0)) if m > 1 else 1.0
        scaled = scaled * harmonic
    ranks = np.arange(1, idx.size + 1)
    q = np.minimum.accumulate((scaled / ranks)[::-1])[::-1]
    out[ordered_idx] = np.minimum(q, 1.0)
    return out


def bh_fdr(pvalues_1d: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted probabilities, preserving NaNs."""
    return adjust_fdr(pvalues_1d, "bh")


def by_fdr(pvalues_1d: np.ndarray) -> np.ndarray:
    """Return Benjamini-Yekutieli adjusted probabilities, preserving NaNs."""
    return adjust_fdr(pvalues_1d, "by")


def validate_integer(value: int, name: str, minimum: Optional[int] = None) -> int:
    """Accept Python and NumPy integer scalars and enforce an optional minimum."""
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return result


def sample_circular_shifts(
    length: int, draws: int, random_state: Optional[int]
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return sorted shifts, draw multiplicities, and a replayable seed.

    Draws are uniform with replacement over the full shift group. Using the
    scalar call's int64 dtype in each chunk preserves its PCG64 stream.
    """
    length = validate_integer(length, "length", minimum=1)
    draws = validate_integer(draws, "draws", minimum=0)
    seed = (
        int(np.random.SeedSequence().entropy)
        if random_state is None
        else validate_integer(random_state, "random_state", minimum=0)
    )
    rng = np.random.default_rng(seed)
    counts: Counter[int] = Counter()
    for start in range(0, draws, _SHIFT_DRAW_CHUNK_SIZE):
        size = min(draws - start, _SHIFT_DRAW_CHUNK_SIZE)
        sample = rng.integers(0, length, size=size, dtype=np.int64)
        shifts, multiplicities = np.unique(sample, return_counts=True)
        counts.update(dict(zip(shifts.tolist(), multiplicities.tolist())))

    shifts = np.array(sorted(counts), dtype=np.int64)
    multiplicities = np.fromiter(
        (counts[shift] for shift in shifts), dtype=np.int64, count=shifts.size
    )
    return shifts, multiplicities, seed


def stationary_bootstrap_indices(
    T: int, p: float = 0.1, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Generate stationary bootstrap indices.

    Args:
        T: Length of the series.
        p: Probability of starting a new block (1/p = expected block length).
        rng: Random generator instance.

    Returns:
        Array of indices of length T.
    """
    if rng is None:
        rng = np.random.default_rng()
    if T <= 1:
        return np.arange(max(T, 0))
    out = np.empty(T, dtype=int)
    i = int(rng.integers(0, T))
    out[0] = i
    for t in range(1, T):
        if rng.random() < p:
            i = int(rng.integers(0, T))
        else:
            i = (i + 1) % T
        out[t] = i
    return out


def stationary_bootstrap_1d(
    x: np.ndarray, p: float = 0.1, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Resample 1D array using stationary bootstrap.

    Args:
        x: Input array.
        p: Probability of starting a new block.
        rng: Random generator instance.

    Returns:
        Resampled array of same length.
    """
    if rng is None:
        rng = np.random.default_rng()
    T = len(x)
    if T <= 1:
        return x.copy()
    idx = stationary_bootstrap_indices(T, p=p, rng=rng)
    return x[idx]
