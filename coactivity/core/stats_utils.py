"""Statistical utilities for co-activity analysis.

Provides FDR correction methods and bootstrap helpers.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def bh_fdr(pvalues_1d: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR control.

    Args:
        pvalues_1d: 1D array of p-values (may contain NaN).

    Returns:
        Array of q-values (FDR-adjusted p-values). NaNs preserved.
    """
    p = pvalues_1d.copy()
    idx = np.where(~np.isnan(p))[0]
    if idx.size == 0:
        return p
    ps = p[idx]
    order = np.argsort(ps)
    ranked = ps[order]
    m = float(len(ranked))
    ranks = np.arange(1, len(ranked) + 1)
    q = ranked * m / ranks
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.full_like(p, np.nan, dtype=float)
    out[idx[order]] = q
    return out


def by_fdr(pvalues_1d: np.ndarray) -> np.ndarray:
    """Benjamini-Yekutieli FDR control (robust under dependence).

    q_i = p_(i) * m * c(m) / i, with c(m) = sum_{k=1..m} 1/k.

    Args:
        pvalues_1d: 1D array of p-values (may contain NaN).

    Returns:
        Array of q-values. NaNs preserved.
    """
    p = pvalues_1d.copy()
    idx = np.where(~np.isnan(p))[0]
    if idx.size == 0:
        return p
    ps = p[idx]
    order = np.argsort(ps)
    ranked = ps[order]
    m = float(len(ranked))
    c_m = np.sum(1.0 / np.arange(1.0, m + 1.0)) if m > 1 else 1.0
    ranks = np.arange(1, len(ranked) + 1)
    q = ranked * m * c_m / ranks
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    out = np.full_like(p, np.nan, dtype=float)
    out[idx[order]] = q
    return out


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
