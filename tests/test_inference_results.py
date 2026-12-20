"""Regression contracts spanning preprocessing, inference and graph evidence."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coactivity import PairwiseResult, TemporalAnalyzer


def frame(values, freq="1min"):
    return pd.DataFrame(values, index=pd.date_range("2026-01-01", periods=len(next(iter(values.values()))), freq=freq, tz="UTC"))


@pytest.mark.parametrize("aggregation", ["max", "mean", "sum", "any"])
@pytest.mark.parametrize("fill", ["zero", "ffill", "nan"])
def test_empty_and_all_missing_buckets_preserve_recorded_support(aggregation, fill):
    index = pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:00:20Z",
                            "2026-01-01T00:02:00Z", "2026-01-01T00:03:00Z"])
    data = pd.DataFrame({"a": [1, np.nan, 0, np.nan], "b": [0, 0, 1, np.nan]}, index=index)
    analyzer = TemporalAnalyzer(data, resample_agg=aggregation, fill_missing=fill, max_lag_minutes=0)
    assert analyzer.get_observation_counts(recorded=True).at["a", "b"] == 2
    assert analyzer.df_resampled.iloc[0, 0] == 1  # partial bucket is a recorded subtotal
    if fill == "nan":
        assert analyzer.df_resampled.iloc[[1, 3]].isna().all().all()
        assert analyzer.get_observation_counts().at["a", "b"] == 2
    else:
        assert analyzer.get_observation_counts().at["a", "b"] == 4
        expected = [[0, 0], [0, 0]] if fill == "zero" else [[1, 0], [0, 1]]
        np.testing.assert_array_equal(analyzer.df_resampled.iloc[[1, 3]].to_numpy(), expected)


def test_missingness_is_not_activity_and_complete_pairs_remain_testable():
    data = frame({"a": [1, 0, np.nan, np.nan], "b": [0, 1, np.nan, np.nan],
                  "c": [1, 0, 1, 0], "d": [0, 1, 0, 1], "unobserved": [np.nan] * 4})
    analyzer = TemporalAnalyzer(data, fill_missing="nan", max_lag_minutes=0)
    assert analyzer.get_jaccard_matrix().at["a", "b"] == 0
    assert analyzer.mcc_matrix().at["a", "b"] == -1
    assert analyzer.kappa_matrix().at["a", "b"] == -1
    assert analyzer.ochiai_matrix().at["a", "b"] == 0
    assert analyzer.overlap_matrix().at["a", "b"] == 0
    assert analyzer.get_jaccard_matrix()["unobserved"].isna().all()
    assert analyzer.get_observation_counts().at["a", "b"] == 2
    result = analyzer.jaccard_perm_result(perms=31, random_state=8)
    assert result.pvalues["a"].isna().all()
    assert result.pvalues.at["c", "d"] == 1
    assert result.metadata["tested_pairs"] == 1
    assert result.metadata["candidate_pairs"] == 10
    assert analyzer.event_sync_index().loc["a"].isna().all()
    p, _ = analyzer.event_sync_index_perm_pvals(perms=11, random_state=8)
    assert p["a"].isna().all() and np.isfinite(p.at["c", "d"])
    assert set(result.to_graph(q_threshold=1).edges) == {("c", "d")}
    assert set(result.to_graph().nodes) == set(data.columns)


def test_disjoint_support_and_observed_idle_are_distinct():
    data = frame({"a": [1, np.nan, np.nan, np.nan], "b": [np.nan, 1, np.nan, np.nan],
                  "idle": [0, 0, 0, 0], "idle2": [0, 0, 0, 0]})
    analyzer = TemporalAnalyzer(data, fill_missing="nan", max_lag_minutes=0)
    for metric in [analyzer.get_jaccard_matrix, analyzer.mcc_matrix, analyzer.kappa_matrix,
                   analyzer.ochiai_matrix, analyzer.overlap_matrix]:
        assert np.isnan(metric().at["a", "b"])
        assert metric().at["idle", "idle2"] == 0


def test_ewma_preserves_gap_and_lag_description_without_inference():
    data = frame({"a": [0, 1, 0, 0, 1], "b": [1, 0, 0, 1, np.nan]})
    raw = TemporalAnalyzer(data, fill_missing="nan", corr_method="pearson", max_lag_minutes=1)
    r, lag, p, q = raw.compute_crosscorr_with_lag(method="pearson")
    assert r.at["a", "b"] == pytest.approx(1)
    assert lag.at["a", "b"] == 60
    assert np.isnan(p.at["a", "b"]) and np.isnan(q.at["a", "b"])
    smooth = TemporalAnalyzer(data, fill_missing="nan", ewma_alpha=.5, max_lag_minutes=1)
    assert np.isnan(smooth.df_for_corr.iloc[-1, 1])
    result = smooth.crosscorr_perm_result(perms=19, random_state=1, n_jobs=1)
    assert result.pvalues.isna().all().all()
    assert result.metadata["residual_missing_bins"] == (0, 1)


def test_imputed_and_recorded_support_are_visible_in_result_and_graph():
    data = frame({"a": [1, 0, np.nan, 1], "b": [1, 0, 0, 1]})
    result = TemporalAnalyzer(data, fill_missing="zero", max_lag_minutes=0).jaccard_perm_result(perms=19, random_state=2)
    assert result.support.at["a", "b"] == 4
    assert result.observed_support.at["a", "b"] == 3
    assert result.metadata["imputed_bins"] == (1, 0)
    edge = result.to_graph(q_threshold=1)["a"]["b"]
    assert edge["support"] == 4 and edge["observed_support"] == 3


def test_elapsed_cap_and_event_tolerance_are_floored():
    x = np.random.default_rng(17).normal(size=40)
    data = frame({"leader": x, "follower": np.roll(x, 2)}, freq="75s")
    analyzer = TemporalAnalyzer(data, resample_period="75s", max_lag_minutes=2, corr_method="pearson")
    finite_lags = analyzer.get_crosscorr_best_lag_seconds().to_numpy()
    assert np.nanmax(np.abs(finite_lags)) <= 75
    r, lag, _, _ = analyzer.compute_crosscorr_with_lag(method="pearson", max_lag_minutes=2.5)
    assert r.at["leader", "follower"] == pytest.approx(1)
    assert lag.at["leader", "follower"] == -150
    pulses = frame({"a": [0, 0, 1, 0, 0, 0, 0, 0], "b": [0, 0, 0, 0, 1, 0, 0, 0]}, freq="75s")
    events = TemporalAnalyzer(pulses, resample_period="75s", max_lag_minutes=0)
    assert events.event_sync_index(tau_seconds=120).at["a", "b"] == 0
    assert events.event_sync_index(tau_seconds=150).at["a", "b"] == 1


def test_ambiguous_sign_and_lag_do_not_erase_the_tested_statistic():
    data = frame({"a": [0, 0, 1, 1], "b": [0, 1, 1, 0]})
    analyzer = TemporalAnalyzer(data, max_lag_minutes=1, corr_method="pearson")
    result = analyzer.crosscorr_perm_result(perms=19, method="pearson", random_state=4, n_jobs=1)
    assert result.statistic.at["a", "b"] == pytest.approx(1)
    assert np.isnan(result.correlation.at["a", "b"])
    assert np.isnan(result.lag_seconds.at["a", "b"])
    assert np.isnan(result.support.at["a", "b"])
    assert np.isfinite(result.pvalues.at["a", "b"])
    cutoff = result.qvalues.at["a", "b"]
    edge = result.to_graph(q_threshold=cutoff)["a"]["b"]
    assert edge["weight"] == pytest.approx(1)


def test_zero_lag_runtime_test_and_tuple_parity():
    x = np.random.default_rng(7).normal(size=30)
    analyzer = TemporalAnalyzer(frame({"a": x, "b": x ** 3}), max_lag_minutes=0)
    assert analyzer.get_crosscorr_max().empty
    result = analyzer.crosscorr_perm_result(perms=27, max_lag_minutes=0, random_state=12, n_jobs=1)
    p, q = analyzer.crosscorr_pvals_max_lag_perm(perms=27, max_lag_minutes=0, random_state=12, n_jobs=1)
    pd.testing.assert_frame_equal(p, result.pvalues)
    pd.testing.assert_frame_equal(q, result.qvalues)
    assert result.lag_seconds.at["a", "b"] == 0
    assert result.metadata["max_lag_steps"] == 0


@pytest.mark.parametrize("fdr", ["bh", "by"])
def test_jaccard_public_run_matches_direct_set_rotation_oracle(fdr):
    data = frame({"a": [1, 0, 0, 0, 0], "b": [1, 1, 0, 0, 0],
                  "idle": [0] * 5, "idle2": [0] * 5})
    analyzer = TemporalAnalyzer(data, max_lag_minutes=0)
    result = analyzer.jaccard_perm_result(perms=41, random_state=19, fdr_method=fdr)
    rng = np.random.default_rng(19)
    shifts = [int(rng.integers(0, 5)) for _ in range(41)]
    hits = sum(len({s % 5} & {0, 1}) / len({s % 5} | {0, 1}) >= .5 for s in shifts)
    assert result.pvalues.at["a", "b"] == (hits + 1) / 42
    assert result.pvalues.at["a", "idle"] == 1
    assert np.isnan(result.pvalues.at["idle", "idle2"])
    p, q = analyzer.jaccard_perm_pvals(perms=41, random_state=19, fdr_method=fdr)
    pd.testing.assert_frame_equal(p, result.pvalues)
    pd.testing.assert_frame_equal(q, result.qvalues)
    assert result.metadata["identity_draws"] == shifts.count(0)
    assert result.metadata["tested_pairs"] == 5


def test_same_run_graph_survives_new_runs_and_mutated_analyzer_caches():
    x = np.random.default_rng(23).normal(size=40)
    analyzer = TemporalAnalyzer(frame({"a": x, "b": np.roll(x, 3) ** 3}), max_lag_minutes=1)
    result = analyzer.crosscorr_perm_result(perms=9, max_lag_minutes=3, method="pearson", random_state=3, n_jobs=1)
    before = result.to_graph(q_threshold=1)["a"]["b"].copy()
    analyzer.crosscorr_qval.iloc[:, :] = 0
    analyzer.df_for_corr.iloc[:, :] = 0
    analyzer.jaccard_perm_result(perms=31, random_state=4)
    assert result.to_graph(q_threshold=1)["a"]["b"] == before
    assert result.metadata["max_lag_steps"] == 3
    assert result.metadata["correlation_method"] == "pearson"
    assert isinstance(result, PairwiseResult)


@pytest.mark.parametrize("method", ["jaccard_perm_pvals", "crosscorr_pvals_max_lag_perm", "event_sync_index_perm_pvals"])
@pytest.mark.parametrize("budget", [1.5, True, np.float64(3)])
def test_permutation_budgets_are_integer_not_truncated(method, budget):
    analyzer = TemporalAnalyzer(frame({"a": [0, 1, 0, 1], "b": [1, 0, 1, 0]}), max_lag_minutes=0)
    with pytest.raises(TypeError):
        getattr(analyzer, method)(perms=budget)


@pytest.mark.parametrize("method", ["jaccard_perm_pvals", "crosscorr_pvals_max_lag_perm", "event_sync_index_perm_pvals", "compute_correlation_pq", "compute_crosscorr_with_lag"])
def test_fdr_typos_do_not_silently_choose_bh(method):
    analyzer = TemporalAnalyzer(frame({"a": [0, 1, 0, 1], "b": [1, 0, 1, 0]}), max_lag_minutes=0)
    with pytest.raises(ValueError):
        getattr(analyzer, method)(fdr_method="bhy")


def test_daily_dst_grid_requires_explicit_elapsed_policy():
    data = pd.DataFrame({"a": [0, 1, 0, 1], "b": [1, 0, 1, 0]},
                        index=pd.date_range("2026-03-07", periods=4, freq="D", tz="America/New_York"))
    with pytest.raises(ValueError, match="constant elapsed spacing"):
        TemporalAnalyzer(data, resample_period="D", max_lag_minutes=0)


def test_duplicate_labels_and_infinity_fail_before_analysis():
    data = frame({"a": [0, 1, 0, 1], "b": [1, 0, 1, 0]})
    data.columns = ["same", "same"]
    with pytest.raises(ValueError, match="unique"):
        TemporalAnalyzer(data)
    data.columns = ["a", "b"]
    data = data.astype(float)
    data.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        TemporalAnalyzer(data)


@pytest.mark.parametrize("method", ["jaccard_perm_result", "crosscorr_perm_result"])
@pytest.mark.parametrize("case", ["empty", "single", "all_missing"])
def test_result_with_no_testable_pairs_keeps_available_labels(method, case):
    if case == "empty":
        data = pd.DataFrame()
    elif case == "single":
        data = frame({"a": [1]})
    else:
        data = frame({"a": [np.nan] * 4, "b": [np.nan] * 4})
    analyzer = TemporalAnalyzer(data, max_lag_minutes=0, fill_missing="nan")
    result = getattr(analyzer, method)(perms=7, random_state=1)
    assert result.pvalues.isna().all().all()
    assert result.metadata["tested_pairs"] == 0
    assert set(result.to_graph().nodes) == set(data.columns)


@pytest.mark.parametrize("method", ["jaccard_perm_result", "crosscorr_perm_result"])
def test_public_results_preserve_mixed_large_integer_account_ids(method):
    labels = pd.Index([2**53 + 1, 0.5], dtype=object)
    data = pd.DataFrame(
        [[1, 1], [0, 0], [1, 0], [0, 1]],
        index=pd.date_range("2026-01-01", periods=4, freq="1min"), columns=labels,
    )
    analyzer = TemporalAnalyzer(data, max_lag_minutes=0)
    result = getattr(analyzer, method)(perms=19, random_state=1)
    assert list(result.qvalues.columns) == [2**53 + 1, 0.5]
    assert list(result.qvalues.index) == list(result.to_graph())
    assert list(analyzer.get_observation_counts().columns) == list(labels)
    for matrix in (*analyzer.compute_correlation_pq(), analyzer.event_sync_index()):
        assert list(matrix.columns) == list(labels)
    for matrix in analyzer.event_sync_index_perm_pvals(perms=19, random_state=1):
        assert list(matrix.columns) == list(labels)
