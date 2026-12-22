"""Run each oracle against Python and, if installed, the separate ABI3 wheel."""

from itertools import combinations_with_replacement, product
from math import comb

import numpy as np
import pytest

from coactivity import native


@pytest.fixture(params=["python", "rust"] if native.available() else ["python"])
def backend(request):
    return request.param


def test_dispatch(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(native, "import_module", missing)
    assert native.resolve_backend() == "python"
    assert native.resolve_backend("python") == "python"
    with pytest.raises(native.NativeUnavailableError):
        native.resolve_backend("rust")
    with pytest.raises(ValueError):
        native.resolve_backend("bogus")

    # Never hide a broken extension dependency or protocol mismatch.
    monkeypatch.setattr(native, "import_module", lambda name: missing("dependency"))
    with pytest.raises(ModuleNotFoundError):
        native.resolve_backend()
    monkeypatch.setattr(native, "import_module", lambda name: object())
    with pytest.raises(native.NativeUnavailableError):
        native.resolve_backend()


def test_order_extreme_range_and_ties(backend):
    ticks = [-(2**63), -1, 0, 1, 2**63 - 1]
    pairs = list(product(ticks, repeat=2))
    for tol in (0, 1, 2, 2**63, 2**64 - 1):
        expected = tuple(
            sum(((b - a > tol) - (a - b > tol)) == sign for a, b in pairs)
            for sign in (1, 0, -1)
        )
        left, right = zip(*pairs)
        assert (
            native.order_counts(
                np.array(left), right, tolerance_us=tol, backend=backend
            )
            == expected
        )
    assert native.order_counts([], [], backend=backend) == (0, 0, 0)


def _max_matching(a, b, tol):
    if not a or not b:
        return 0
    # Brute force all legal match assignments, including leaving a[0] out.
    best = _max_matching(a[1:], b, tol)
    for j, stamp in enumerate(b):
        if abs(a[0] - stamp) <= tol:
            best = max(best, 1 + _max_matching(a[1:], b[:j] + b[j + 1 :], tol))
    return best


def test_coincidences_against_exhaustive_matchings(backend):
    series = [
        seq for n in range(4) for seq in combinations_with_replacement((-2, 0, 1), n)
    ]
    for a, b, tol in product(series, series, (0, 1, 2)):
        assert native.coincidence_counts(
            a, b, tolerance_us=tol, backend=backend
        ) == _max_matching(a, b, tol)


def test_all_supported_coin_tails(backend):
    for n in range(64):
        for k in range(n + 1):
            assert native.sign_tail(k, n, backend=backend) == (
                sum(comb(n, i) for i in range(k, n + 1)),
                2**n,
            )


def test_contract_errors(backend):
    with pytest.raises(ValueError, match="aligned"):
        native.order_counts([1], [], backend=backend)
    with pytest.raises(ValueError, match="sorted"):
        native.coincidence_counts([], [1, 0], backend=backend)
    with pytest.raises(ValueError):
        native.sign_tail(1, 64, backend=backend)
    for invalid in (True, 1.0, None, np.timedelta64(10, "ms")):
        with pytest.raises(TypeError):
            native.order_counts([0], [invalid], backend=backend)
    with pytest.raises(ValueError):
        native.order_counts([], [], tolerance_us=-1, backend=backend)
    with pytest.raises(OverflowError):
        native.order_counts([], [], tolerance_us=2**64, backend=backend)
    with pytest.raises(OverflowError):
        native.order_counts([2**63], [0], backend=backend)
    with pytest.raises(OverflowError):
        native.order_counts(np.array([2**63], dtype=np.uint64), [0], backend=backend)
    with pytest.raises(ValueError):
        native.order_counts(np.zeros((1, 2)), [], backend=backend)


@pytest.mark.parametrize("length", [0, 1, 2, 7, 8, 9, 63, 64, 65, 127, 129, 257])
def test_bit_boundaries_and_labeled_shifts(backend, length):
    from coactivity.core import overlap
    from coactivity.core.stats_utils import sample_circular_shifts

    rng = np.random.default_rng(length)
    data = rng.choice([-3.0, 0.0, 1.0], size=(length, 10), p=[0.1, 0.7, 0.2])
    data[:, :2] = 0
    data[::3, 3] = np.nan
    data[:, 5] = np.nan
    data[:, 6] = 1.0
    shifts, weights, _ = sample_circular_shifts(max(length, 1), 501 if length else 0, 7)
    for panel in [data, data[::-1, ::-1], data[:, 0:0], data[:, :1]]:
        expected = overlap.binary_counts(panel)
        actual = native.binary_counts(panel, backend=backend)
        for field, target in vars(expected).items():
            np.testing.assert_array_equal(getattr(actual, field), target)
        expected = overlap.jaccard_permutation_counts(panel, shifts, weights)
        for jobs in (1, 2, 7):
            counts, eligible = native.jaccard_permutation_counts(
                panel, shifts, weights, n_jobs=jobs, backend=backend
            )
            np.testing.assert_array_equal(counts, expected[0])
            np.testing.assert_array_equal(eligible, expected[1])
            assert counts.dtype == np.dtype("int64") and eligible.dtype == bool


def test_exhaustive_small_weighted_rolls(backend):
    # Every pair of complete four-bin traces, plus an unavailable series.
    data = np.array(list(product([0.0, 1.0], repeat=4)) + [[0, np.nan, 0, 0]]).T
    shifts = [0, 1, 2, 3]
    weights = [2, 5, 1, 4]
    counts, eligible = native.jaccard_permutation_counts(
        data, shifts, weights, backend=backend, n_jobs=3
    )
    for pos, (i, j) in enumerate(zip(*np.triu_indices(data.shape[1], 1))):
        a, b = data[:, i], data[:, j]
        valid = not (np.isnan(a).any() or np.isnan(b).any()) and (a.any() or b.any())
        assert eligible[pos] == valid
        if valid:
            observed = np.dot(a, b)
            expected = sum(
                w
                for s, w in zip(shifts, weights)
                if np.dot(np.roll(a, s), b) >= observed
            )
            assert counts[pos] == expected
        else:
            assert counts[pos] == 0


def test_invalid_panel_jobs_and_resource_limits(backend):
    from functools import partial

    compute = partial(native.jaccard_permutation_counts, backend=backend)
    values = np.ones((8, 4))
    for invalid in (0, -1, 65):
        with pytest.raises(ValueError):
            compute(values, [1], [5], n_jobs=invalid)
    with pytest.raises(TypeError):
        compute(values, [1.2], [1])
    with pytest.raises(ValueError, match="aligned"):
        compute(values, [1], [5, 1])
    with pytest.raises(ValueError, match="shifts"):
        compute(values, [-1], [1])
    with pytest.raises(OverflowError):
        compute(values, [0, 1], [2**63 - 1, 1])
    counts, _ = compute(values, [0], [2**63 - 1])
    assert counts.tolist() == [2**63 - 1] * 6
    with pytest.raises(ValueError, match="work limit"):
        compute(np.zeros((3, 2048)), np.zeros(1000), np.ones(1000))
    with pytest.raises(ValueError, match="bounded"):
        native.binary_counts(np.empty((0, 2049)), backend=backend)
    with pytest.raises(ValueError, match="finite"):
        native.binary_counts(np.array([[np.inf]]), backend=backend)
    with pytest.raises(TypeError):
        native.binary_counts(np.array([["a"]]), backend=backend)


@pytest.mark.parametrize("fdr_method", ["bh", "by"])
@pytest.mark.parametrize("fill_missing", ["nan", "zero"])
def test_public_jaccard_exact_backend_replay(backend, fdr_method, fill_missing):
    import pandas as pd
    from coactivity import TemporalAnalyzer

    rng = np.random.default_rng(438)
    frame = pd.DataFrame(
        (rng.random((67, 8)) < 0.2).astype(float),
        index=pd.date_range("2028-01-01", periods=67, freq="min"),
    )
    frame.iloc[::5, 2] = np.nan
    frame.iloc[:, -2:] = 0
    analyzer = TemporalAnalyzer(frame, fill_missing=fill_missing, max_lag_minutes=0)
    options = dict(perms=319, random_state=10, fdr_method=fdr_method)
    reference = analyzer.jaccard_perm_result(**options)
    result = analyzer.jaccard_perm_result(**options, backend=backend)
    for field in ["statistic", "pvalues", "qvalues", "support", "observed_support"]:
        target = getattr(reference, field)
        actual = getattr(result, field)
        pd.testing.assert_frame_equal(actual, target, check_exact=True)
        assert actual.to_numpy().tobytes() == target.to_numpy().tobytes()
    metadata = dict(result.metadata)
    if backend == "rust":
        assert metadata.pop("native_version")
        assert metadata["backend"] == "rust_packed"
        metadata["backend"] = "serial_gemm"
    assert metadata == dict(reference.metadata)


def test_public_explicit_backend_contract(monkeypatch):
    import pandas as pd
    from coactivity import TemporalAnalyzer

    frame = pd.DataFrame(
        np.ones((5, 2)), index=pd.date_range("2028-01-01", periods=5, freq="min")
    )
    analyzer = TemporalAnalyzer(frame, max_lag_minutes=0)
    with pytest.raises(ValueError, match="backend"):
        analyzer.jaccard_perm_result(backend="unknown")
    if native.available():
        with pytest.raises(ValueError, match="draws"):
            analyzer.jaccard_perm_result(perms=1_000_001, backend="rust")

    def missing(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(native, "import_module", missing)
    with pytest.raises(native.NativeUnavailableError):
        analyzer.jaccard_perm_result(backend="rust")
    assert analyzer.jaccard_perm_result().metadata["backend"] == "serial_gemm"
