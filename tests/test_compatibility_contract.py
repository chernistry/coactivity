"""Small public API fixtures recorded before adding the long-event interface."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coactivity import PairwiseResult, TemporalAnalyzer


def _panel(**values):
    periods = len(next(iter(values.values())))
    index = pd.date_range("2026-01-01", periods=periods, freq="45s", tz="UTC")
    return TemporalAnalyzer(
        pd.DataFrame(values, index=index),
        resample_period="45s",
        fill_missing="nan",
        max_lag_minutes=0,
    )


@pytest.mark.parametrize("method,factor", [("by", 1 + 1 / 2 + 1 / 3), ("bh", 1)])
def test_seeded_jaccard_single_family_and_replay(method, factor):
    active = [int(i in {0, 2, 5, 8}) for i in range(17)]
    analyzer = _panel(
        dispatch=active, queue=active, audit=[1] + [0] * 16, gap=[np.nan] + active[1:]
    )
    kwargs = dict(perms=23, random_state=7, fdr_method=method)
    run = analyzer.jaccard_perm_result(**kwargs)
    assert isinstance(run, PairwiseResult)
    assert run.metadata["candidate_pairs"] == 6
    assert run.metadata["tested_pairs"] == 3
    assert run.metadata["identity_draws"] == 2
    assert run.metadata["pvalue_floor_sampled_identity"] == 3 / 24
    assert run.observed_support.at["gap", "queue"] == 16
    assert run.statistic.at["gap", "queue"] == 1
    assert run.pvalues["gap"].isna().all() and run.qvalues["gap"].isna().all()

    # Only identity reproduces the complete overlap. Moving dispatch or
    # queue onto the singleton takes a shift in {0, 9, 12, 15} (5 draws).
    upper = np.triu_indices(3, k=1)
    np.testing.assert_array_equal(run.pvalues.to_numpy()[upper], [3 / 24, 6 / 24, 6 / 24])
    # Step-up at rank 3 also improves the first pair's adjusted probability.
    np.testing.assert_allclose(run.qvalues.to_numpy()[upper], factor / 4)
    p, q = analyzer.jaccard_perm_pvals(**kwargs)
    pd.testing.assert_frame_equal(p, run.pvalues)
    pd.testing.assert_frame_equal(q, run.qvalues)
    graph = run.to_graph(q_threshold=run.qvalues.at["dispatch", "queue"])
    assert len(graph.edges) == 3 and graph.degree["gap"] == 0


def test_elapsed_lag_sign_support_and_maximum_reference():
    analyzer = _panel(dispatch=[0, 1, 2, 0, 3, 0, 2], queue=[0, 0, 1, 2, 0, 3, 0])
    kwargs = dict(perms=23, random_state=0, max_lag_minutes=1, method="pearson", n_jobs=1)
    run = analyzer.crosscorr_perm_result(**kwargs)
    assert run.metadata["max_lag_steps"] == 1
    assert run.lag_seconds.at["dispatch", "queue"] == -45
    assert run.lag_seconds.at["queue", "dispatch"] == 45
    assert run.support.at["dispatch", "queue"] == 6
    # Of the seven rotations of queue, only identity reaches |r| = 1 at
    # any offset in {-1,0,1}. Seed 0 samples identity three times.
    assert run.pvalues.at["dispatch", "queue"] == 4 / 24
    p, q = analyzer.crosscorr_pvals_max_lag_perm(**kwargs)
    pd.testing.assert_frame_equal(p, run.pvalues)
    pd.testing.assert_frame_equal(q, run.qvalues)
    edge = run.to_graph(q_threshold=4 / 24)["queue"]["dispatch"]
    assert (edge["lag_row"], edge["lag_column"], edge["lag_seconds"]) == (
        "dispatch", "queue", -45
    )


def test_left_censored_first_bin_and_one_to_one_onsets():
    analyzer = _panel(
        initial=[1, 1, 0, 0, 0],
        dispatch=[0, 1, 0, 1, 0],
        queue=[0, 0, 1, 0, 0],
    )
    score = analyzer.event_sync_index(tau_seconds=45)
    assert score.at["initial", "dispatch"] == 0
    assert score.at["dispatch", "queue"] == pytest.approx(1 / np.sqrt(2))
    p, q = analyzer.event_sync_index_perm_pvals(tau_seconds=45, perms=9, random_state=1)
    assert p["initial"].isna().all() and q["initial"].isna().all()
