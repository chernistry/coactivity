"""Integration tests for coactivity.core.analysis."""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from coactivity.core.analysis import TemporalAnalyzer
from coactivity.synthetic import generate_activity

requires_louvain = pytest.mark.skipif(
    importlib.util.find_spec("community") is None,
    reason="optional dependency python-louvain is not installed",
)


@pytest.fixture
def activity_df() -> pd.DataFrame:
    """Create sample activity DataFrame."""
    date_rng = pd.date_range(
        start="2023-01-01 00:00",
        end="2023-01-01 01:00",
        freq="1min",
        tz="UTC",
    )
    data = {
        "Alice": [1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0,
                  0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0,
                  0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1,
                  1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1],
        "Bob": [0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1,
                1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0,
                0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1,
                1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1],
        "Charlie": [1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0,
                    0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1,
                    1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1,
                    0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1],
    }
    return pd.DataFrame(data, index=date_rng).astype(bool)


@pytest.fixture
def analyzer(activity_df: pd.DataFrame) -> TemporalAnalyzer:
    """Create TemporalAnalyzer instance."""
    return TemporalAnalyzer(
        activity_df,
        resample_period="2min",
        correlation_threshold=0.3,
        jaccard_threshold=0.2,
    )


class TestTemporalAnalyzerInit:
    """Tests for TemporalAnalyzer initialization."""

    def test_init_with_data(self, activity_df: pd.DataFrame) -> None:
        analyzer = TemporalAnalyzer(activity_df, resample_period="2min")
        assert not analyzer.df_resampled.empty
        assert len(analyzer.account_list) == 3

    def test_init_empty_df(self) -> None:
        analyzer = TemporalAnalyzer(pd.DataFrame())
        assert analyzer.df_resampled.empty
        assert analyzer.account_list == []


class TestCorrelationMatrix:
    """Tests for correlation matrix computation."""

    def test_correlation_matrix_shape(self, analyzer: TemporalAnalyzer) -> None:
        corr = analyzer.get_correlation_matrix()
        assert corr.shape == (3, 3)

    def test_correlation_matrix_symmetric(self, analyzer: TemporalAnalyzer) -> None:
        corr = analyzer.get_correlation_matrix()
        assert np.allclose(corr.values, corr.values.T, equal_nan=True)

    def test_correlation_diagonal_is_one(self, analyzer: TemporalAnalyzer) -> None:
        corr = analyzer.get_correlation_matrix()
        diag = np.diag(corr.values)
        assert np.allclose(diag, 1.0)


class TestJaccardMatrix:
    """Tests for Jaccard matrix computation."""

    def test_jaccard_matrix_shape(self, analyzer: TemporalAnalyzer) -> None:
        jacc = analyzer.get_jaccard_matrix()
        assert jacc.shape == (3, 3)

    def test_jaccard_values_in_range(self, analyzer: TemporalAnalyzer) -> None:
        jacc = analyzer.get_jaccard_matrix()
        assert np.all(jacc.values >= 0)
        assert np.all(jacc.values <= 1)


class TestSignificantPairs:
    """Tests for significant pair detection."""

    def test_get_significant_pairs(self, analyzer: TemporalAnalyzer) -> None:
        pairs = analyzer.get_significant_pairs(threshold=0.1)
        assert isinstance(pairs, list)
        for (u1, u2), val in pairs:
            assert abs(val) >= 0.1

    def test_get_significant_jaccard_pairs(self, analyzer: TemporalAnalyzer) -> None:
        pairs = analyzer.get_significant_jaccard_pairs(threshold=0.1)
        assert isinstance(pairs, list)
        for (u1, u2), val in pairs:
            assert val >= 0.1


class TestGraphBuilding:
    """Tests for graph building methods."""

    def test_build_correlation_graph(self, analyzer: TemporalAnalyzer) -> None:
        graph = analyzer.build_correlation_graph(threshold=0.1)
        assert graph.number_of_nodes() == 3
        # Community detection may fail with negative weights, so just check nodes exist
        assert set(graph.nodes()) == {"Alice", "Bob", "Charlie"}

    def test_build_combined_graph(self, analyzer: TemporalAnalyzer) -> None:
        graph = analyzer.build_combined_graph(
            corr_threshold=0.1,
            jaccard_threshold=0.1,
        )
        assert graph.number_of_nodes() == 3



class TestOverlapIndices:
    """Binary overlap matrices."""

    @pytest.mark.parametrize(
        "name", ["mcc_matrix", "kappa_matrix", "ochiai_matrix", "overlap_matrix"]
    )
    def test_shape_and_symmetry(self, analyzer: TemporalAnalyzer, name: str) -> None:
        mat = getattr(analyzer, name)()
        assert mat.shape == (3, 3)
        assert np.allclose(mat.values, mat.values.T)

    def test_identical_series_score_one(self) -> None:
        idx = pd.date_range("2023-01-01", periods=60, freq="1min", tz="UTC")
        s = pd.Series(([1] * 5 + [0] * 5) * 6, index=idx)
        df = pd.DataFrame({"a": s, "b": s, "c": 1 - s})
        an = TemporalAnalyzer(df, resample_period="1min", max_lag_minutes=0)
        assert an.get_jaccard_matrix().loc["a", "b"] == pytest.approx(1.0)
        assert an.ochiai_matrix().loc["a", "b"] == pytest.approx(1.0)
        assert an.mcc_matrix().loc["a", "b"] == pytest.approx(1.0)
        assert an.mcc_matrix().loc["a", "c"] == pytest.approx(-1.0)
        assert an.get_jaccard_matrix().loc["a", "c"] == pytest.approx(0.0)


class TestPlantedGroup:
    """Statistics on synthetic data with a planted group."""

    @pytest.fixture
    def planted(self):
        df, group = generate_activity(n_accounts=8, group_size=4, n_steps=1440, seed=3)
        an = TemporalAnalyzer(df, resample_period="1min", max_lag_minutes=2)
        return an, group

    def test_group_has_higher_jaccard(self, planted) -> None:
        an, group = planted
        jacc = an.get_jaccard_matrix()
        others = [c for c in jacc.columns if c not in group]
        inside = jacc.loc[group, group].values[np.triu_indices(len(group), 1)]
        outside = jacc.loc[group, others].values.ravel()
        assert inside.min() > outside.max()

    def test_crosscorr_perm_pvalues(self, planted) -> None:
        an, group = planted
        p, q = an.crosscorr_pvals_max_lag_perm(perms=200, random_state=0, n_jobs=1)
        assert p.shape == (8, 8)
        others = [c for c in p.columns if c not in group]
        inside = p.loc[group, group].values[np.triu_indices(len(group), 1)]
        outside = p.loc[group, others].values.ravel()
        assert np.all((p.values[np.triu_indices(8, 1)] > 0) & (p.values[np.triu_indices(8, 1)] <= 1))
        assert np.median(inside) < np.median(outside)

    def test_jaccard_perm_pvalues_shape(self, planted) -> None:
        an, _group = planted
        p, _q = an.jaccard_perm_pvals(perms=50, random_state=0)
        assert p.shape == (8, 8)

    def test_event_sync_index(self, planted) -> None:
        an, group = planted
        esi = an.event_sync_index(tau_seconds=120)
        assert esi.shape == (8, 8)
        assert np.all(esi.values[~np.isnan(esi.values)] >= 0)
        p, _q = an.event_sync_index_perm_pvals(
            tau_seconds=120, perms=50, random_state=0
        )
        assert p.shape == (8, 8)

    def test_crosscorr_lag_matrix_is_antisymmetric(self, planted) -> None:
        an, _group = planted
        lag = an.get_crosscorr_best_lag_seconds().values
        # Ambiguous directions are unavailable in both mirrored positions.
        assert np.allclose(lag, -lag.T, equal_nan=True)

    @requires_louvain
    def test_communities(self, planted) -> None:
        an, group = planted
        graph = an.build_correlation_graph(threshold=0.5)
        communities = an.get_communities(graph)
        assert sorted(sum(communities.values(), [])) == sorted(an.account_list)

    def test_graph_without_community_package_message(self, monkeypatch, planted) -> None:
        import coactivity.core.analysis as mod

        monkeypatch.setattr(mod, "community_louvain", None)
        an, _group = planted
        with pytest.raises(ImportError, match="python-louvain"):
            an.get_communities()


@pytest.mark.parametrize("fdr", ["bh", "by"])
@pytest.mark.parametrize("path", ["cached_lag", "runtime_lag", "perm_lag", "correlation", "jaccard", "esi"])
def test_fdr_pair_matrix_mirroring(fdr, path):
    """Each unordered hypothesis is corrected once, then copied both ways."""
    from coactivity.core.stats_utils import bh_fdr, by_fdr

    x = np.random.default_rng(17).integers(0, 2, size=80)
    frame = pd.DataFrame(
        {"a": x, "b": x.copy(), "c": np.zeros_like(x)},
        index=pd.date_range("2024-01-01", periods=len(x), freq="1min"),
    )
    an = TemporalAnalyzer(frame, max_lag_minutes=1, corr_method="pearson")
    if path == "cached_lag":
        # Constructor defaults to BY; exercise both branches of the same method.
        if fdr == "by":
            p, q = an.get_crosscorr_pvals(), an.get_crosscorr_qvals()
        else:
            _, _, p, q = an._calculate_cross_correlations_with_lag(
                method="pearson", max_lag_minutes=1, fdr_method=fdr
            )
    elif path == "runtime_lag":
        _, _, p, q = an.compute_crosscorr_with_lag(method="pearson", fdr_method=fdr)
    elif path == "perm_lag":
        p, q = an.crosscorr_pvals_max_lag_perm(
            perms=99, random_state=8, n_jobs=1, method="pearson", fdr_method=fdr
        )
    elif path == "correlation":
        _, p, q = an.compute_correlation_pq(method="pearson", fdr_method=fdr)
    elif path == "jaccard":
        p, q = an.jaccard_perm_pvals(perms=99, random_state=8, fdr_method=fdr)
    else:
        p, q = an.event_sync_index_perm_pvals(
            tau_seconds=0, perms=99, random_state=8, fdr_method=fdr
        )
    assert list(p.index) == list(q.index) == list(q.columns) == ["a", "b", "c"]
    assert np.isfinite(p.loc["a", "b"])
    assert np.isfinite(q.loc["a", "b"])
    iu = np.triu_indices(3, 1)
    correction = bh_fdr if fdr == "bh" else by_fdr
    expected = correction(p.to_numpy()[iu])
    np.testing.assert_allclose(q.to_numpy()[iu], expected, equal_nan=True)
    np.testing.assert_allclose(q.to_numpy(), q.to_numpy().T, equal_nan=True)
    assert np.isnan(np.diag(p)).all() and np.isnan(np.diag(q)).all()
    assert np.all((q.to_numpy()[np.isfinite(q)] >= 0) & (q.to_numpy()[np.isfinite(q)] <= 1))
    if path != "jaccard":
        assert np.isnan(p.loc["a", "c"]) and np.isnan(q.loc["a", "c"])
        assert np.isnan(q.loc["c", "a"]) and np.isnan(q.loc["c", "b"])
    if path in {"cached_lag", "runtime_lag", "correlation"}:
        assert p.loc["a", "b"] < 0.001
        assert q.loc["a", "b"] < 0.01
        np.testing.assert_allclose(p.to_numpy(), p.to_numpy().T, equal_nan=True)


def test_significant_pair_and_graph_from_qvalues_only():
    """Disable other edge criteria so an all-NaN q matrix cannot pass."""
    x = np.random.default_rng(17).integers(0, 2, size=80)
    frame = pd.DataFrame(
        {"a": x, "b": x.copy()},
        index=pd.date_range("2024-01-01", periods=len(x), freq="1min"),
    )
    an = TemporalAnalyzer(frame, max_lag_minutes=1, corr_method="pearson")
    pairs = an.get_crosscorr_significant_pairs(q_threshold=0.01)
    assert [pair for pair, _ in pairs] == [("a", "b")]
    assert pairs[0][1]["q"] == pytest.approx(pairs[0][1]["p"])
    for runtime in (False, True):
        graph = an.build_combined_graph(
            corr_threshold=2.0, jaccard_threshold=2.0, qval_threshold=0.01,
            use_runtime_xcorr=runtime,
        )
        assert set(graph.edges()) == {("a", "b")}
        assert graph["a"]["b"]["qval"] is not None


@pytest.mark.parametrize("cached", [True, False])
def test_undefined_lag_pairs_never_become_significant(cached):
    x = np.random.default_rng(17).integers(0, 2, size=80)
    frame = pd.DataFrame(
        {"a": x, "b": x.copy(), "constant": np.zeros_like(x)},
        index=pd.date_range("2024-01-01", periods=len(x), freq="1min"),
    )
    an = TemporalAnalyzer(frame, max_lag_minutes=1 if cached else 0, corr_method="pearson")
    p, q = an.crosscorr_pvals_max_lag_perm(
        perms=99, max_lag_minutes=1, random_state=8, n_jobs=1,
        method="pearson", fdr_method="bh",
    )
    assert np.isfinite(q.loc["a", "b"])
    assert np.isnan(p.loc["a", "constant"]) and np.isnan(q.loc["a", "constant"])
    assert np.isnan(p.loc["constant", "b"]) and np.isnan(q.loc["constant", "b"])
    if cached:
        assert {pair for pair, _ in an.get_crosscorr_significant_pairs(q_threshold=1)} == {("a", "b")}
        for runtime in (False, True):
            graph = an.build_combined_graph(
                corr_threshold=2.0, jaccard_threshold=2.0, qval_threshold=1.0,
                use_runtime_xcorr=runtime,
            )
            assert set(graph.edges()) == {("a", "b")}


@pytest.mark.parametrize("ones,bucket", [(1, 5), (3, 10)])
@pytest.mark.parametrize("path", ["cached", "runtime", "perm_cached", "perm_uncached"])
def test_mean_resampled_fractional_constants_have_no_lag_significance(ones, bucket, path):
    """Supported binary inputs can become constant nonbinary resampled values."""
    values = np.tile([1] * ones + [0] * (bucket - ones), 80)
    frame = pd.DataFrame(
        {"a": values, "b": values.copy()},
        index=pd.date_range("2024-01-01", periods=len(values), freq=f"{60 // bucket}s"),
    )
    an = TemporalAnalyzer(
        frame, resample_agg="mean", corr_method="pearson",
        max_lag_minutes=0 if path == "perm_uncached" else 1,
    )
    assert (an.df_for_corr.to_numpy() == ones / bucket).all()
    if path == "cached":
        assert np.isnan(an.get_crosscorr_max().loc["a", "b"])
        p, q = an.get_crosscorr_pvals(), an.get_crosscorr_qvals()
    elif path == "runtime":
        r, _, p, q = an.compute_crosscorr_with_lag(method="pearson", max_lag_minutes=1)
        assert np.isnan(r.loc["a", "b"])
    else:
        p, q = an.crosscorr_pvals_max_lag_perm(
            perms=99, max_lag_minutes=1, random_state=8, n_jobs=1,
            method="pearson", fdr_method="by",
        )
    assert np.isnan(p.to_numpy()).all()
    assert np.isnan(q.to_numpy()).all()
    if path == "cached":
        assert an.get_crosscorr_significant_pairs(q_threshold=0.05) == []
        for runtime in (False, True):
            graph = an.build_combined_graph(
                corr_threshold=2.0, jaccard_threshold=2.0, qval_threshold=0.05,
                use_runtime_xcorr=runtime,
            )
            assert list(graph.edges()) == []


@pytest.mark.parametrize("offset,scale", [(1e8, 1.0), (0.0, 1e-150), (0.0, 1e150)])
def test_lag_correlation_is_stable_under_affine_scaling(offset, scale):
    """A finite nonconstant signal keeps the Pearson statistic at any scale."""
    from scipy.stats import pearsonr

    rng = np.random.default_rng(117)
    x = rng.normal(size=80)
    y = 0.4 * x + rng.normal(size=80)
    frame = pd.DataFrame(
        {"a": offset + scale * x, "b": offset + scale * y},
        index=pd.date_range("2024-01-01", periods=len(x), freq="1min"),
    )
    an = TemporalAnalyzer(frame, max_lag_minutes=0, corr_method="pearson")
    r, _, p, q = an.compute_crosscorr_with_lag(method="pearson", max_lag_minutes=0)
    expected = pearsonr(frame["a"].to_numpy(), frame["b"].to_numpy())[0]
    assert r.loc["a", "b"] == pytest.approx(expected, abs=1e-12)
    assert np.isfinite(p.loc["a", "b"]) and np.isfinite(q.loc["a", "b"])


def test_lag_permutation_uses_requested_method_and_window():
    rng = np.random.default_rng(17)
    signal = rng.lognormal(size=72)
    frame = pd.DataFrame(
        {"a": signal, "b": np.roll(signal, 3) ** 2, "constant": 0.5},
        index=pd.date_range("2026-01-01", periods=len(signal), freq="1min"),
    )
    cached_different = TemporalAnalyzer(frame, max_lag_minutes=1, corr_method="spearman")
    cached_matching = TemporalAnalyzer(frame, max_lag_minutes=3, corr_method="pearson")
    arguments = dict(
        perms=123, max_lag_minutes=3, method="pearson", random_state=7, n_jobs=1
    )

    matching_p, matching_q = cached_matching.crosscorr_pvals_max_lag_perm(**arguments)
    different_p, different_q = cached_different.crosscorr_pvals_max_lag_perm(**arguments)

    pd.testing.assert_frame_equal(different_p, matching_p)
    pd.testing.assert_frame_equal(different_q, matching_q)
    assert matching_p.at["a", "b"] < 0.08
    assert matching_p["constant"].isna().all()


def test_jaccard_permutation_mirrors_one_test_per_unordered_pair():
    rng = np.random.default_rng(19)
    frame = pd.DataFrame(
        {
            "a": rng.integers(0, 2, 120),
            "b": rng.integers(0, 2, 120),
            "idle_a": 0,
            "idle_b": 0,
        },
        index=pd.date_range("2026-01-01", periods=120, freq="1min"),
    )
    analyzer = TemporalAnalyzer(frame, max_lag_minutes=2)
    p, q = analyzer.jaccard_perm_pvals(perms=123, random_state=19)
    pd.testing.assert_frame_equal(p, p.T)
    pd.testing.assert_frame_equal(q, q.T)
    assert np.isnan(p.at["idle_a", "idle_b"])
    assert np.isnan(q.at["idle_a", "idle_b"])
    assert p.at["a", "idle_a"] == 1
    assert analyzer.jaccard_perm_pvals(perms=0)[0].empty
    assert analyzer.event_sync_index_perm_pvals(perms=0)[0].empty
