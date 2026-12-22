"""Optional kernels. The standard distribution works without a Rust install.

Use backend="python" for the reference implementation or "rust" to require
the optional extension. "auto" falls back only when the extension is absent.
"""

from __future__ import annotations

from importlib import import_module
from math import comb
from typing import Sequence

import numpy as np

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
    if getattr(module, "API_VERSION", None) != 1:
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
