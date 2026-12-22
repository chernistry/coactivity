"""Compare identical Jaccard runs with packed permutation counts, including I/O."""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
import platform
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from coactivity import native, TemporalAnalyzer
from coactivity.core import analysis


def _timed(func, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = func()
        times.append(perf_counter() - start)
    return median(times), result


def compare(steps, width, draws, repeats):
    rng = np.random.default_rng(20261220)
    data = (rng.random((steps, width)) < 0.08).astype(float)
    data[:, -2:] = 0
    frame = pd.DataFrame(
        data, index=pd.date_range("2026-01-01", periods=steps, freq="min")
    )
    pack, _ = _timed(lambda: native._packed(data), repeats)
    runs = {}
    expected = None
    for backend, jobs in [("python", 1), ("rust", 1), ("rust", 4)]:
        binary, _ = _timed(lambda: native.binary_counts(data, backend=backend), repeats)
        count = partial(native.jaccard_permutation_counts, backend=backend, n_jobs=jobs)

        def analyze():
            analyzer = TemporalAnalyzer(frame, max_lag_minutes=0)
            return analyzer.jaccard_perm_pvals(
                perms=draws, random_state=19, fdr_method="by"
            )

        # Swap one imported function in this benchmark process only.
        with patch.object(analysis, "jaccard_permutation_counts", count):
            elapsed, result = _timed(analyze, repeats)
        output = tuple(x.to_numpy().tobytes() for x in result)
        if expected is None:
            expected = output
        if output != expected:
            raise AssertionError("p/q bytes differ")
        runs[f"{backend}_{jobs}"] = {"binary_s": binary, "end_to_end_s": elapsed}
    return {"shape": [steps, width], "draws": draws, "pack_s": pack, "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    native.resolve_backend("rust")
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "machine": platform.machine(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "blas": {
                    k: os.getenv(k)
                    for k in (
                        "OPENBLAS_NUM_THREADS",
                        "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS",
                    )
                },
                "repeats": args.repeats,
                "seeds": [20261220, 19],
                "cases": [
                    compare(*case, args.repeats)
                    for case in (
                        (128, 4, 10),
                        (1440, 12, 200),
                        (5760, 24, 1000),
                        (2880, 48, 4000),
                    )
                ],
            },
            indent=2,
        )
    )
