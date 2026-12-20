"""Run real process pools outside pytest with an importable main module."""

import multiprocessing
import os
import sys
import warnings
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata

from coactivity.core import lag
from coactivity.core.stats_utils import by_fdr

_original_worker = lag._worker_batch


def _checked_worker(shifts, multiplicities):
    assert os.getpid() != int(os.environ["COACTIVITY_TEST_PARENT_PID"])
    prepared = lag._worker_input
    assert prepared is not None
    assert prepared.arr.flags.c_contiguous and not prepared.arr.flags.writeable
    assert not prepared.observed.flags.writeable
    return _original_worker(shifts, multiplicities)


def _failing_worker(*_):
    raise OSError("Worker calculation failed")


def _probabilities(counts, observed, budget):
    upper = np.triu_indices_from(counts, k=1)
    pvalues = (counts[upper] + 1) / (budget + 1)
    pvalues[~np.isfinite(observed[upper])] = np.nan
    return pvalues, by_fdr(pvalues)


def main(context):
    if context != "default":
        multiprocessing.set_start_method(context)
    os.environ["COACTIVITY_TEST_PARENT_PID"] = str(os.getpid())
    values = np.random.default_rng(187).binomial(2, 0.4, size=(17, 5)).astype(float)
    values[:, 2] = values[:, 1]
    values[:, 4] = 1 / 3
    draws = np.random.default_rng(43).integers(0, len(values), size=51)
    shifts, multiplicities = np.unique(draws, return_counts=True)
    assert multiplicities[shifts == 0].item() > 1
    assert len(shifts) % 3

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for prepared in (values, rankdata(values, axis=0, method="average")):
            observed = lag.scan_lags(prepared, 2).statistic
            serial, _ = lag.permutation_counts(
                prepared, 2, observed, shifts, multiplicities
            )
            expected_p, expected_q = _probabilities(serial, observed, len(draws))
            for ordered in (prepared, np.asfortranarray(prepared)):
                statistic = lag.scan_lags(ordered, 2).statistic
                np.testing.assert_array_equal(statistic, observed)
                with patch.object(lag, "_worker_batch", _checked_worker):
                    parallel, execution = lag.permutation_counts(
                        ordered,
                        2,
                        statistic,
                        shifts,
                        multiplicities,
                        n_jobs=2,
                        batch_size=3,
                    )
                assert set(execution) == {"backend", "workers"}
                assert execution["backend"] == "process_pool"
                assert 1 <= execution["workers"] <= 2
                np.testing.assert_array_equal(parallel, serial)
                actual_p, actual_q = _probabilities(parallel, statistic, len(draws))
                np.testing.assert_array_equal(actual_p, expected_p)
                np.testing.assert_array_equal(actual_q, expected_q)

        if context == "spawn":
            with patch.object(lag, "_worker_batch", _failing_worker):
                try:
                    lag.permutation_counts(
                        prepared,
                        2,
                        observed,
                        shifts,
                        multiplicities,
                        n_jobs=2,
                        batch_size=3,
                    )
                except OSError as error:
                    assert str(error) == "Worker calculation failed"
                else:
                    raise AssertionError(
                        "The worker calculation error did not propagate"
                    )


if __name__ == "__main__":
    main(sys.argv[1])
