"""Optional kernels. The standard distribution works without a Rust install.

Use backend="python" for the reference implementation or "rust" to require
the optional extension. "auto" falls back only when the extension is absent.
"""

from __future__ import annotations

from importlib import import_module
from math import comb
from typing import Sequence

import numpy as np

from .core import overlap
from .core.stats_utils import validate_integer


class NativeUnavailableError(ImportError):
    """An explicitly requested extension is unavailable or incompatible."""


def _extension(backend: str):
    if backend == "python":
        return None
    if backend not in ("auto", "rust"):
        raise ValueError("backend must be 'auto', 'python' or 'rust'")
    try:
        module = import_module("_coactivity_native")
    except ModuleNotFoundError as exc:
        if exc.name != "_coactivity_native":
            raise
        if backend == "auto":
            return None
        raise NativeUnavailableError(
            "install the optional coactivity-native wheel"
        ) from exc
    if getattr(module, "API_VERSION", None) != 2:
        raise NativeUnavailableError("incompatible coactivity-native API")
    return module


def resolve_backend(backend: str = "auto") -> str:
    """Resolve a backend name for recording in replay metadata."""
    return "rust" if _extension(backend) is not None else "python"


def available() -> bool:
    """Return whether a compatible extension is installed."""
    return resolve_backend() == "rust"


def _timestamps(values: Sequence[int]) -> list[int]:
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError("timestamps must be one-dimensional")
        if values.dtype.kind not in "iu":
            raise TypeError("timestamps must be integers")
        if values.dtype.kind == "u" and values.size and int(values.max()) >= 2**63:
            raise OverflowError("timestamp outside int64 range")
        return values.tolist()
    result = [validate_integer(value, "timestamp") for value in values]
    if any(not -(2**63) <= value < 2**63 for value in result):
        raise OverflowError("timestamp outside int64 range")
    return result


def _tolerance(value: int) -> int:
    value = validate_integer(value, "tolerance_us", minimum=0)
    if value >= 2**64:
        raise OverflowError("tolerance outside uint64 range")
    return value


def order_counts(
    left_us: Sequence[int],
    right_us: Sequence[int],
    *,
    tolerance_us: int = 0,
    backend: str = "auto",
) -> tuple[int, int, int]:
    """Count (left first, tie, right first) for aligned UTC microseconds.

    Each pair is one observation. Differences up to tolerance_us are ties.
    """
    left, right = _timestamps(left_us), _timestamps(right_us)
    tol = _tolerance(tolerance_us)
    ext = _extension(backend)
    if ext is not None:
        return ext.order_counts(left, right, tol)
    if len(left) != len(right):
        raise ValueError("timestamp vectors must be aligned")
    first = tied = last = 0
    for a, b in zip(left, right):
        if abs(a - b) <= tol:
            tied += 1
        elif a < b:
            first += 1
        else:
            last += 1
    return first, tied, last


def coincidence_counts(
    left_us: Sequence[int],
    right_us: Sequence[int],
    *,
    tolerance_us: int = 0,
    backend: str = "auto",
) -> int:
    """Greedily match sorted UTC microseconds one-to-one within tolerance."""
    left, right = _timestamps(left_us), _timestamps(right_us)
    tol = _tolerance(tolerance_us)
    ext = _extension(backend)
    if ext is not None:
        return ext.coincidence_counts(left, right, tol)
    for times in (left, right):
        if any(a > b for a, b in zip(times, times[1:])):
            raise ValueError("timestamp vectors must be sorted")
    i = j = matches = 0
    while i < len(left) and j < len(right):
        if abs(left[i] - right[j]) <= tol:
            matches += 1
            i += 1
            j += 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
    return matches


def sign_tail(successes: int, trials: int, *, backend: str = "auto") -> tuple[int, int]:
    """Exact numerator and denominator of P(Binomial(trials, .5) >= successes).

    Use only for a prespecified direction and independent fair signs. The
    63-trial ceiling ensures both integers fit an unsigned 64-bit output.
    """
    successes = validate_integer(successes, "successes")
    trials = validate_integer(trials, "trials")
    if not 0 <= successes <= trials <= 63:
        raise ValueError("require 0 <= successes <= trials <= 63")
    ext = _extension(backend)
    if ext is not None:
        return ext.sign_tail(successes, trials)
    return sum(comb(trials, k) for k in range(successes, trials + 1)), 1 << trials


def _panel(values):
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("values must be a two-dimensional time-by-series array")
    if values.shape[1] > 2048 or values.size > 67_108_864:
        raise ValueError("panel exceeds the bounded kernel shape")
    return values


def _packed(values):
    values = overlap._validated_values(values)
    usable = ~np.isnan(values)
    active = (values != 0) & usable
    return (
        np.packbits(active.T, axis=1, bitorder="little").tobytes(),
        np.packbits(usable.T, axis=1, bitorder="little").tobytes(),
        values.shape,
    )


def binary_counts(values: np.ndarray, *, backend: str = "auto") -> overlap.BinaryCounts:
    """Pairwise overlap and margins on jointly usable time bins."""
    values = _panel(values)
    ext = _extension(backend)
    if ext is None:
        return overlap.binary_counts(values)
    n = values.shape[1]
    intersection, row, support = (
        np.asarray(array, dtype=np.float64).reshape(n, n)
        for array in ext.binary_counts(*_packed(values))
    )
    return overlap.BinaryCounts(intersection, row, row.T, support)


def jaccard_permutation_counts(
    values: np.ndarray,
    shifts: np.ndarray,
    multiplicities: np.ndarray,
    *,
    n_jobs: int = 1,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted upper-triangle exceedances and eligibility for explicit shifts.

    Draw shifts once with core.stats_utils.sample_circular_shifts and replay
    their multiplicities with either backend. The Python reference runs serially.
    """
    values = _panel(values)
    length, width = values.shape
    n_jobs = validate_integer(n_jobs, "n_jobs", minimum=1)
    if n_jobs > 64:
        raise ValueError("n_jobs must be in [1, 64]")
    shifts = np.asarray(shifts)
    multiplicities = np.asarray(multiplicities)
    _check_shift_work(length, width, shifts.size)
    ext = _extension(backend)
    if ext is None:
        return overlap.jaccard_permutation_counts(values, shifts, multiplicities)
    shifts, weights, _ = overlap._validated_shifts(length, shifts, multiplicities)
    counts, eligible = ext.jaccard_permutation_counts(
        *_packed(values), shifts.tolist(), weights.tolist(), n_jobs
    )
    return np.asarray(counts, dtype=np.int64), np.asarray(eligible, dtype=bool)


def _check_shift_work(length: int, width: int, entries: int) -> None:
    words = (length + 63) // 64
    steps = width * (width - 1) // 2 * words * entries
    if entries > 1_000_000 or steps > 1_000_000_000:
        raise ValueError("permutation work limit exceeded")


def _prepare_jaccard(values: np.ndarray, draws: int) -> str:
    """Validate optional engine limits before allocating or drawing shifts."""
    extension = _extension("rust")
    length, width = _panel(values).shape
    if draws > 1_000_000:
        raise ValueError("Rust analysis accepts at most 1,000,000 draws")
    _check_shift_work(length, width, min(length, draws))
    return extension.__version__
