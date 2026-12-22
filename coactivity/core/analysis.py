"""Pairwise co-activity analysis of activity time series.

`TemporalAnalyzer` takes a DataFrame with a DatetimeIndex and one column per
account, resamples it, and computes correlation, lagged cross-correlation,
overlap indices (Jaccard, MCC, kappa, Ochiai, overlap coefficient) and event
synchronisation, with permutation or parametric p-values and FDR control. It
can also build a graph of significant pairs and detect communities.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from coactivity.core.graph_builder import GraphBuilder
from coactivity.core.stats_utils import (
    adjust_fdr, sample_circular_shifts, validate_fdr_method, validate_integer,
)
from coactivity.core.lag import scan_lags, permutation_counts
from coactivity.core.overlap import binary_counts, overlap_score, jaccard_permutation_counts
from coactivity.core.results import PairwiseResult
from coactivity._version import __version__

from scipy.stats import t as student_t

try:
    from scipy.stats import ConstantInputWarning
except ImportError:  # older SciPy

    class ConstantInputWarning(Warning):  # type: ignore[no-redef]
        pass


import logging
import os
import warnings
from numbers import Real


try:
    import community.community_louvain as community_louvain
except ImportError:  # optional dependency: python-louvain
    community_louvain = None  # type: ignore

_LOUVAIN_MESSAGE = (
    "Community detection needs the optional package python-louvain. "
    "Install the package with the [community] extra."
)
_MIN_JACCARD_PERM_BINS = 3
_MIN_LAG_PERM_BINS = 4

logger = logging.getLogger(__name__)


# --- TemporalAnalyzer Class ---
class TemporalAnalyzer:
    """
    Analyze pairwise co-activity across a set of account activity series.

    Focus areas:
    - Correlation and cross-correlation (with lag search and FDR correction)
    - Binary-activity overlap indices (Jaccard, MCC, kappa, Ochiai, overlap)
    - Event synchronisation
    - Graph of significant pairs and community detection
    """

    def __init__(
        self,
        activity_df: pd.DataFrame,
        resample_period: str = "1min",
        correlation_threshold: float = 0.6,
        jaccard_threshold: float = 0.18,
        ewma_alpha: Optional[float] = None,
        # Resampling/NaN policy
        resample_agg: str = "max",  # one of: max|mean|sum|any
        fill_missing: str = "zero",  # one of: zero|ffill|nan
        # Cross-correlation options
        max_lag_minutes: int = 15,
        corr_method: str = "spearman",
        # Multiple testing correction
        fdr_alpha: float = 0.05,
    ):
        """
        Initialize analyzer with activity data and preprocessing options.

        Args:
            activity_df: DateTimeIndex DataFrame; columns are accounts; values 0/1.
            resample_period: Resampling rule or 'auto'.
            correlation_threshold: Default correlation significance threshold.
            jaccard_threshold: Default Jaccard significance threshold.
            ewma_alpha: Optional EWMA smoothing factor in (0, 1].
            resample_agg: Aggregation for resampling (max|mean|sum|any).
            fill_missing: Missing policy for resampled frame (zero|ffill|nan).
            max_lag_minutes: Max lag window for cross-correlation search.
            corr_method: Correlation method ('spearman' or 'pearson').
            fdr_alpha: Alpha for FDR correction (BH/BY).
        """
        self.default_correlation_threshold: float = correlation_threshold
        self.default_jaccard_threshold: float = jaccard_threshold  # New attribute
        self.df_resampled: pd.DataFrame
        self.correlation_matrix: pd.DataFrame
        self.jaccard_matrix: pd.DataFrame
        self.account_list: List[str]
        self.resample_offset: pd.DateOffset | pd.Timedelta | None = None
        self.resample_seconds: Optional[float] = None
        # Store new options
        self.ewma_alpha: Optional[float] = (
            ewma_alpha if (ewma_alpha is None or 0 < ewma_alpha <= 1.0) else None
        )
        if ewma_alpha is not None and self.ewma_alpha is None:
            logger.warning(
                "ewma_alpha (%s) is outside valid range (0,1]. Disabling EWMA.",
                ewma_alpha,
            )
        self.max_lag_minutes = self._nonnegative_duration(max_lag_minutes, "max_lag_minutes")
        self.corr_method = self._correlation_method(corr_method)
        self.fdr_alpha: float = float(fdr_alpha)
        if not np.isfinite(self.fdr_alpha) or not 0 < self.fdr_alpha <= 1:
            raise ValueError("fdr_alpha must be finite and in (0, 1]")
        self.fill_missing: str = (fill_missing or "zero").lower()
        if self.fill_missing not in ("zero", "ffill", "nan"):
            raise ValueError("fill_missing must be zero, ffill, or nan")
        self.resample_agg: str = (resample_agg or "max").lower()
        if self.resample_agg not in ("max", "mean", "sum", "any"):
            raise ValueError("resample_agg must be max, mean, sum, or any")

        self.account_list = activity_df.columns.tolist()
        if activity_df.empty:
            logger.warning(
                "TemporalAnalyzer initialized with an empty DataFrame."
            )
            self.df_resampled = activity_df.iloc[:0].astype(float)
            self.df_for_corr = self.df_resampled.copy()
            self._recorded_mask = self.df_resampled.notna()
            self._remember_result_axes()
            self.correlation_matrix = pd.DataFrame()
            self.jaccard_matrix = pd.DataFrame()  # Initialize empty
            # Initialize cross-correlation related placeholders to avoid attribute errors
            self.crosscorr_max = pd.DataFrame()
            self.crosscorr_best_lag_seconds = pd.DataFrame()
            self.crosscorr_pval = pd.DataFrame()
            self.crosscorr_qval = pd.DataFrame()
            return

        if not activity_df.columns.is_unique:
            raise ValueError("Account labels must be unique")
        for account in self.account_list:
            try:
                hash(account)
            except TypeError as exc:
                raise ValueError("Account labels must be hashable") from exc
            missing = pd.isna(account)
            if account is None or (np.ndim(missing) == 0 and bool(missing)):
                raise ValueError("Account labels must not be missing")
        if not isinstance(activity_df.index, pd.DatetimeIndex):
            raise ValueError("activity_df must have a DatetimeIndex")
        if activity_df.index.hasnans:
            raise ValueError("Activity timestamps must not be missing")
        activity_df_numeric: pd.DataFrame = activity_df.astype(float)
        if np.isinf(activity_df_numeric.to_numpy()).any():
            raise ValueError("Activity values must be finite or NaN")

        # Determine resample frequency (supports 'auto'). If 'auto', we
        # estimate a reasonable bucket size from the median spacing of points.
        if (resample_period or "").lower() == "auto":
            resample_period = self._auto_resample_period(activity_df_numeric.index)
        # Resample and fill missing according to policy
        if self.resample_agg == "max" or self.resample_agg == "any":
            agg = "max"
        elif self.resample_agg == "sum":
            agg = "sum"
        else:
            agg = "mean"
        resampler = activity_df_numeric.resample(resample_period)
        df_rs = resampler.sum(min_count=1) if agg == "sum" else resampler.agg(agg)
        self._recorded_mask = df_rs.notna()
        if self.fill_missing == "zero":
            df_rs = df_rs.fillna(0)
        elif self.fill_missing == "ffill":
            df_rs = df_rs.ffill()
        # else: "nan" keeps NaNs
        self.df_resampled = df_rs
        logger.info(
            "Activity data resampled to %s. Shape: %s",
            resample_period,
            self.df_resampled.shape,
        )

        # Cache frequency info once
        self._infer_resample_offset_and_seconds()  # Cache step size in seconds

        # Prepare frame for correlation (preprocessing is optional)
        self.df_for_corr: pd.DataFrame = self._prepare_corr_frame(self.df_resampled)
        self._remember_result_axes()

        # Core matrices
        self.correlation_matrix = self._calculate_correlations(method=self.corr_method)
        self.jaccard_matrix = self._calculate_jaccard_indices()

        # Cross-correlation scan with lag selection and FDR
        if self.max_lag_minutes > 0 and len(self.account_list) >= 2:
            (
                self.crosscorr_max,
                self.crosscorr_best_lag_seconds,
                self.crosscorr_pval,
                self.crosscorr_qval,
            ) = self._calculate_cross_correlations_with_lag(
                method=self.corr_method,
                max_lag_minutes=self.max_lag_minutes,
                fdr_alpha=self.fdr_alpha,
                fdr_method="by",
            )
        else:
            self.crosscorr_max = pd.DataFrame()
            self.crosscorr_best_lag_seconds = pd.DataFrame()
            self.crosscorr_pval = pd.DataFrame()
            self.crosscorr_qval = pd.DataFrame()

    # ---- Preprocessing for correlation ----
    def _prepare_corr_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a float copy, optionally EWMA-smoothed, for correlations.

        The binary frame used for overlap indices is not smoothed.
        """
        out = df.astype(float).copy()
        if self.ewma_alpha is not None:
            out = out.ewm(alpha=self.ewma_alpha, adjust=False).mean()
            # Smoothing must not conceal unresolved observation gaps.
            out = out.where(df.notna())
        return out

    @staticmethod
    def _nonnegative_duration(value, name: str) -> float:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
        return value

    @staticmethod
    def _correlation_method(method: str) -> str:
        if not isinstance(method, str) or method.lower() not in ("pearson", "spearman"):
            raise ValueError("method must be pearson or spearman")
        return method.lower()

    def _infer_resample_offset_and_seconds(self) -> None:
        """Require a fixed elapsed grid, including across timezone transitions."""
        self.resample_nanoseconds = None
        if self.df_resampled.empty:
            self.resample_offset = None
            self.resample_seconds = None
            return
        index = self.df_resampled.index
        offset = index.freq
        try:
            step_ns = int(offset.nanos)
        except (AttributeError, ValueError) as exc:
            raise ValueError("Resampling must use a fixed elapsed-time interval") from exc
        if step_ns <= 0:
            raise ValueError("Resampling interval must be positive")
        if len(index) > 1:
            gaps = index[1:] - index[:-1]
            if not (gaps == pd.Timedelta(step_ns, unit="ns")).all():
                raise ValueError("Resampled bins must have constant elapsed spacing; use UTC across DST")
        self.resample_offset = offset
        self.resample_nanoseconds = step_ns
        self.resample_seconds = step_ns / 1e9

    def _duration_steps(self, seconds: float, name: str) -> int:
        seconds = self._nonnegative_duration(seconds, name)
        if self.resample_seconds is None:
            return 0
        try:
            duration_ns = pd.Timedelta(seconds=seconds).value
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"{name} is outside the supported duration range") from exc
        return int(duration_ns // self.resample_nanoseconds)

    def _lag_steps(self, minutes: float) -> int:
        minutes = self._nonnegative_duration(minutes, "max_lag_minutes")
        return min(self._duration_steps(minutes * 60, "max_lag_minutes"),
                   max(len(self.df_resampled) - 3, 0))

    def _remember_result_axes(self) -> None:
        self._result_index = self.df_resampled.index.copy(deep=True)
        self._result_columns = self.df_resampled.columns.copy(deep=True)

    def _validate_result_axes(self) -> None:
        for name in ("df_resampled", "df_for_corr", "_recorded_mask"):
            frame = getattr(self, name, None)
            if (
                not isinstance(frame, pd.DataFrame)
                or not frame.index.identical(self._result_index)
                or not frame.columns.identical(self._result_columns)
            ):
                raise ValueError(
                    f"{name} axes changed after initialization. Create a new TemporalAnalyzer."
                )
        accounts = getattr(self, "account_list", None)
        if not isinstance(accounts, list) or accounts != self._result_columns.tolist():
            raise ValueError(
                "account_list changed after initialization. Create a new TemporalAnalyzer."
            )

    def _frame(self, values: np.ndarray) -> pd.DataFrame:
        labels = self.df_resampled.columns
        return pd.DataFrame(values, index=labels.copy(), columns=labels.copy(), dtype=float)

    def _lag_array(self, method: str) -> np.ndarray:
        method = self._correlation_method(method)
        frame = self.df_for_corr
        if method == "spearman":
            frame = frame.rank(method="average")
        return np.ascontiguousarray(frame.to_numpy(dtype=float))

    def _pq_from_counts(self, counts, eligible, draws: int, method: str):
        n = len(self.account_list)
        iu = np.triu_indices(n, 1)
        pvec = (np.asarray(counts, dtype=float) + 1.0) / float(draws + 1)
        pvec = np.where(eligible, pvec, np.nan)
        qvec = adjust_fdr(pvec, method)
        p = np.full((n, n), np.nan)
        q = np.full((n, n), np.nan)
        p[iu] = p[iu[1], iu[0]] = pvec
        q[iu] = q[iu[1], iu[0]] = qvec
        return p, q

    def _recorded_support_at_lags(self, lag_steps: np.ndarray) -> np.ndarray:
        mask = self._recorded_mask.to_numpy(dtype=bool)
        T, n = mask.shape
        out = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(i + 1, n):
                if not np.isfinite(lag_steps[i, j]):
                    continue
                k = int(lag_steps[i, j])
                if k >= 0:
                    left, right = mask[k:, i], mask[:T-k, j]
                else:
                    left, right = mask[:T+k, i], mask[-k:, j]
                out[i, j] = out[j, i] = int(np.count_nonzero(left & right))
        return out

    def _run_metadata(self, *, statistic, pvalues, draws, shifts, multiplicities,
                      effective_seed, fdr_method, shifted_side, **extra):
        n = len(self.account_list)
        T = len(self.df_resampled)
        tested = int(np.isfinite(pvalues[np.triu_indices(n, 1)]).sum())
        identity = int(multiplicities[shifts == 0].sum())
        identity_floor = (identity + 1.0) / (draws + 1.0)
        # A cutoff of one includes every finite clipped q-value.
        rank = tested
        if tested and self.fdr_alpha < 1:
            factor = float(np.sum(1.0 / np.arange(1, tested + 1))) if fdr_method == "by" else 1.0
            crossing = identity_floor * tested * factor / self.fdr_alpha
            rank = int(np.ceil(np.nextafter(crossing, -np.inf)))
        usable = self.df_resampled.notna().to_numpy(dtype=bool)
        recorded = self._recorded_mask.to_numpy(dtype=bool)
        return {
            "statistic": statistic,
            "implementation_version": __version__,
            "numpy_version": np.__version__, "pandas_version": pd.__version__,
            "time_bins": T, "resample_seconds": self.resample_seconds,
            "grid_start": str(self.df_resampled.index[0]) if T else None,
            "resample_agg": self.resample_agg, "fill_missing": self.fill_missing,
            "recorded_bins": tuple(int(x) for x in recorded.sum(axis=0)),
            "imputed_bins": tuple(int(x) for x in (usable & ~recorded).sum(axis=0)),
            "residual_missing_bins": tuple(int(x) for x in (~usable).sum(axis=0)),
            "null": "uniform_relative_circular_alignment", "shifted_side": shifted_side,
            "random_state": effective_seed, "rng": "PCG64",
            "draw_design": "uniform_with_replacement", "permutations": draws,
            "unique_shifts": len(shifts), "group_size": T, "identity_draws": identity,
            "pvalue_floor_nominal": 1.0 / (draws + 1.0),
            "pvalue_floor_sampled_identity": identity_floor,
            "candidate_pairs": n * (n - 1) // 2, "tested_pairs": tested,
            "adjusted_pairs": tested, "fdr_method": fdr_method,
            "family_policy": "finite_eligible_upper_triangle",
            "resolution_alpha": self.fdr_alpha,
            "minimum_rejections_at_alpha": rank if 0 < rank <= tested else None,
            **extra,
        }

    def _auto_resample_period(self, idx: pd.Index) -> str:
        """Heuristically choose resample period from timestamp gaps.

        Uses median delta across index; clamps to [60s, 900s]. Returns pandas
        offset alias like '1min', '5min'.
        """
        try:
            if not isinstance(idx, pd.DatetimeIndex) or len(idx) < 3:
                return "1min"
            elapsed_seconds = (idx[1:] - idx[:-1]).total_seconds()
            sec = max(60.0, min(900.0, float(np.median(elapsed_seconds))))
            # round to nearest 30s
            sec = max(60.0, min(900.0, round(sec / 30.0) * 30.0))
            if sec % 60 == 0:
                return f"{int(sec//60)}min"
            else:
                return f"{int(sec)}s"
        except Exception:
            return "1min"


    def _calculate_correlations(self, method: str = "spearman") -> pd.DataFrame:
        """
        Compute account-by-account correlation matrix on the prepared frame.

        Args:
            method: Correlation method ('spearman' or 'pearson').

        Returns:
            pd.DataFrame: Correlation matrix; empty if insufficient data.
        """
        if self.df_resampled.empty or len(self.df_resampled.columns) < 2:
            logger.warning("Not enough data or accounts to calculate correlations.")
            return pd.DataFrame()

        base = (
            self.df_for_corr
            if hasattr(self, "df_for_corr") and not self.df_for_corr.empty
            else self.df_resampled
        )
        corr_matrix: pd.DataFrame = base.corr(method=method)
        logger.info("Correlation matrix calculated using %s method.", method)
        return corr_matrix

    # ---- Cross-correlation with lag search and FDR ----
    def _calculate_cross_correlations_with_lag(
        self, method: str = "spearman", max_lag_minutes: int = 15,
        fdr_alpha: float = 0.05, fdr_method: str = "by",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Cached lag scan with approximate t/Bonferroni p-values."""
        return self.compute_crosscorr_with_lag(
            method=method, max_lag_minutes=max_lag_minutes, fdr_method=fdr_method
        )

    def compute_crosscorr_with_lag(
        self, method: str = "spearman", max_lag_minutes: Optional[int] = None,
        fdr_method: str = "bh",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return signed r, lag seconds, and approximate t/Bonferroni p/q.

        Positive lag means the row follows the column. Numerical ties prefer
        smallest absolute lag; unresolved direction or sign is NaN. Spearman
        uses full-column average ranks before overlapping slices. Inference
        uses the raw maximum independently of ambiguous signed diagnostics.
        """
        method = self._correlation_method(method)
        fdr_method = validate_fdr_method(fdr_method)
        window = self.max_lag_minutes if max_lag_minutes is None else max_lag_minutes
        K = self._lag_steps(window)
        if self.df_resampled.empty or len(self.account_list) < 2:
            empty = pd.DataFrame()
            return empty, empty, empty, empty
        scan = scan_lags(self._lag_array(method), K)
        n = len(self.account_list)
        iu = np.triu_indices(n, 1)
        magnitude, lengths = scan.statistic[iu], scan.reference_support[iu]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = magnitude * np.sqrt(np.maximum(lengths - 2.0, 1.0) /
                                         np.maximum(1e-12, 1.0 - magnitude ** 2))
        pvec = np.minimum(1.0, 2.0 * student_t.sf(t_stat, np.maximum(lengths - 2, 1))
                          * (2 * K + 1))
        complete = self.df_resampled.notna().all(axis=0).to_numpy(dtype=bool)
        valid = (np.isfinite(magnitude) & (lengths >= 3) &
                 complete[iu[0]] & complete[iu[1]])
        pvec[~valid] = np.nan
        qvec = adjust_fdr(pvec, fdr_method)
        p, q = np.full((n, n), np.nan), np.full((n, n), np.nan)
        p[iu] = p[iu[1], iu[0]] = pvec
        q[iu] = q[iu[1], iu[0]] = qvec
        return (self._frame(scan.correlation), self._frame(scan.lag_steps * self.resample_seconds),
                self._frame(p), self._frame(q))

    def crosscorr_pvals_max_lag_perm(
        self, perms: int = 200, max_lag_minutes: Optional[int] = None,
        method: str = "spearman", random_state: Optional[int] = None,
        n_jobs: Optional[int] = None, batch_size: int = 16, fdr_method: str = "by",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Tuple view of crosscorr_perm_result; explicit zero lag is supported.

        Nonpositive integer budgets and insufficient data retain empty frames.
        """
        perms = validate_integer(perms, "perms")
        validate_fdr_method(fdr_method)
        self._correlation_method(method)
        if (perms <= 0 or self.df_resampled.empty or len(self.account_list) < 2
                or len(self.df_resampled) < _MIN_LAG_PERM_BINS):
            return pd.DataFrame(), pd.DataFrame()
        result = self.crosscorr_perm_result(
            perms=perms, max_lag_minutes=max_lag_minutes, method=method,
            random_state=random_state, n_jobs=n_jobs, batch_size=batch_size, fdr_method=fdr_method)
        return result.pvalues, result.qvalues

    def crosscorr_perm_result(
        self, *, perms: int = 200, max_lag_minutes: Optional[int] = None,
        method: str = "spearman", random_state: Optional[int] = None,
        n_jobs: Optional[int] = None, batch_size: int = 16, fdr_method: str = "by",
    ) -> PairwiseResult:
        """One max-|r| circular-shift run with owned evidence and q-only graph.

        Rotate the later column and repeat the full lag scan. Finite-sample
        validity requires the circular null, beyond ordinary stationarity.
        Residual observation gaps make affected pairs untestable.
        """
        self._validate_result_axes()
        perms = validate_integer(perms, "perms", minimum=1)
        batch_size = validate_integer(batch_size, "batch_size", minimum=1)
        if n_jobs is None:
            n_jobs = max(1, min(4, (os.cpu_count() or 2) - 1))
        n_jobs = validate_integer(n_jobs, "n_jobs", minimum=1)
        method, fdr_method = self._correlation_method(method), validate_fdr_method(fdr_method)
        window = self.max_lag_minutes if max_lag_minutes is None else max_lag_minutes
        K = self._lag_steps(window)
        arr = self._lag_array(method)
        T, n = arr.shape
        scan = scan_lags(arr, K)
        shifts, multiplicities, seed = sample_circular_shifts(max(T, 1), perms, random_state)
        if T == 0:
            shifts, multiplicities = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        complete = self.df_resampled.notna().all(axis=0).to_numpy(dtype=bool)
        eligible = np.isfinite(scan.statistic) & complete[:, None] & complete[None, :]
        if T < _MIN_LAG_PERM_BINS:
            eligible[:] = False
        np.fill_diagonal(eligible, False)
        observed = np.where(eligible, scan.statistic, np.nan)
        execution = {"backend": "not_run", "workers": 0}
        counts = np.zeros((n, n), dtype=np.int64)
        if eligible.any():
            counts, execution = permutation_counts(
                arr, K, observed, shifts, multiplicities, n_jobs=n_jobs, batch_size=batch_size)
        iu = np.triu_indices(n, 1)
        p, q = self._pq_from_counts(counts[iu], eligible[iu], perms, fdr_method)
        metadata = self._run_metadata(
            statistic="max_abs_correlation", pvalues=p, draws=perms,
            shifts=shifts, multiplicities=multiplicities, effective_seed=seed,
            fdr_method=fdr_method, shifted_side="later_column_in_input_order",
            correlation_method=method,
            rank_transform="whole_column_average" if method == "spearman" else None,
            ewma_alpha=self.ewma_alpha, max_lag_minutes=float(window),
            max_lag_steps=K, max_lag_seconds=K * (self.resample_seconds or 0),
            lag_convention="positive_row_follows_column", diagnostic_tie_tolerance=1e-12,
            eligibility="complete_resampled_columns_and_defined_lag_statistic",
            minimum_time_bins=_MIN_LAG_PERM_BINS,
            workers_requested=n_jobs, **execution)
        return PairwiseResult(
            statistic=self._frame(scan.statistic), pvalues=self._frame(p), qvalues=self._frame(q),
            support=self._frame(scan.support),
            observed_support=self._frame(self._recorded_support_at_lags(scan.lag_steps)),
            correlation=self._frame(scan.correlation),
            lag_seconds=self._frame(scan.lag_steps * (self.resample_seconds or 0)), metadata=metadata)

    # Accessors for new matrices
    def get_crosscorr_max(self) -> pd.DataFrame:
        return self.crosscorr_max

    def get_crosscorr_best_lag_seconds(self) -> pd.DataFrame:
        return self.crosscorr_best_lag_seconds

    def get_crosscorr_pvals(self) -> pd.DataFrame:
        return self.crosscorr_pval

    def get_crosscorr_qvals(self) -> pd.DataFrame:
        return self.crosscorr_qval

    def get_correlation_matrix(self) -> pd.DataFrame:
        """
        Retrieves the calculated correlation matrix.

        Returns:
            A pandas DataFrame with account-to-account correlations.
        """
        return self.correlation_matrix


    def compute_correlation_matrix(
        self, method: str = "spearman"
    ) -> pd.DataFrame:
        """Compute the correlation matrix of the prepared frame on demand."""
        method = self._correlation_method(method)
        frame: pd.DataFrame | None
        frame = self.df_for_corr
        if frame is None or frame.empty:
            return pd.DataFrame()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConstantInputWarning)
                if method == "pearson":
                    return frame.corr(method="pearson")
                else:
                    return frame.corr(method="spearman")
        except Exception:
            return pd.DataFrame()

    def compute_correlation_pq(
        self,
        method: str = "spearman",
        fdr_method: str = "by",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Compute correlation, p-values and q-values for pairwise correlations.

        Uses t-distribution approximation for p-values from r and sample size.
        Applies BH or BY FDR to upper triangle and mirrors.
        """
        fdr_method = validate_fdr_method(fdr_method)
        mat = self.compute_correlation_matrix(method=method)
        if mat is None or mat.empty:
            empty = pd.DataFrame()
            return empty, empty, empty
        accounts = list(mat.columns)
        n = len(accounts)
        # Effective length: drop NaNs pairwise by using notna mask on both columns
        pvals = np.full((n, n), np.nan, dtype=float)
        iu = np.triu_indices(n, k=1)
        # estimate lag-1 autocorrelation on working frame (for Neff)
        frame0 = self.df_for_corr
        complete = self.df_resampled.notna().all(axis=0).to_numpy(dtype=bool)
        acf1: Dict[int, float] = {}
        if frame0 is not None and not frame0.empty:
            for col_idx, col in enumerate(frame0.columns):
                s = frame0[col]
                try:
                    r1 = float(s.autocorr(lag=1))
                except Exception:
                    r1 = 0.0
                if np.isnan(r1):
                    r1 = 0.0
                acf1[col_idx] = max(-0.99, min(0.99, r1))
        for k in range(len(iu[0])):
            i, j = iu[0][k], iu[1][k]
            if not complete[i] or not complete[j]:
                continue
            # Length without NaN
            s_pair = (
                frame0.iloc[:, [i, j]]
                if (frame0 is not None and frame0.shape[1] >= j + 1)
                else None
            )
            if s_pair is None or s_pair.empty:
                continue
            s2 = s_pair.dropna()
            L = float(len(s2.index))
            if L < 3:
                continue
            r = float(mat.iat[i, j])
            # Effective sample size (Bartlett lag-1 approx)
            r1x = float(acf1.get(i, 0.0))
            r1y = float(acf1.get(j, 0.0))
            neff = L * (1.0 - r1x * r1y) / (1.0 + r1x * r1y)
            neff = float(max(3.0, min(L, neff)))
            with np.errstate(divide="ignore", invalid="ignore"):
                t_stat = r * np.sqrt(max(neff - 2.0, 1.0) / max(1e-12, 1.0 - r * r))
            dfv = max(neff - 2.0, 1.0)
            p = 2.0 * student_t.sf(abs(t_stat), dfv)
            pvals[i, j] = p
            pvals[j, i] = p
        np.fill_diagonal(pvals, np.nan)
        iu = np.triu_indices(n, k=1)
        pvec = pvals[iu]
        qvec = adjust_fdr(pvec, fdr_method)
        qvals = np.full_like(pvals, np.nan, dtype=float)
        qvals[iu] = qvec
        qvals[iu[1], iu[0]] = qvec
        np.fill_diagonal(qvals, np.nan)
        out = (
            mat,
            self._frame(pvals),
            self._frame(qvals),
        )
        return out

    def get_significant_pairs(
        self, threshold: Optional[float] = None
    ) -> List[Tuple[Tuple[str, str], float]]:
        """
        Identifies pairs of accounts with correlation above a given threshold.

        Args:
            threshold: The correlation coefficient threshold. If None, the
                       instance\'s default_correlation_threshold is used.
                       The absolute value of the correlation is compared.

        Returns:
            A list of tuples, where each tuple contains:
            ((account1, account2), correlation_value).
            The list is sorted by the absolute correlation value in descending order.
            Returns an empty list if the correlation matrix is empty.
        """
        current_threshold: float = (
            threshold if threshold is not None else self.default_correlation_threshold
        )

        if self.correlation_matrix.empty:
            return []

        significant_pairs: List[Tuple[Tuple[str, str], float]] = []
        columns: List[str] = self.correlation_matrix.columns.tolist()

        # Iterate over the upper triangle of the matrix
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                account1: str = columns[i]
                account2: str = columns[j]
                correlation_value: float = self.correlation_matrix.iloc[i, j]

                if abs(correlation_value) >= current_threshold:
                    significant_pairs.append(((account1, account2), correlation_value))

        significant_pairs.sort(key=lambda x: abs(x[1]), reverse=True)
        logger.info(
            f"Found {len(significant_pairs)} significant pairs "
            f"with threshold >= {abs(current_threshold):.2f}"
        )
        return significant_pairs

    def get_crosscorr_significant_pairs(
        self,
        q_threshold: Optional[float] = None,
        min_abs_corr: float = 0.0,
    ) -> List[Tuple[Tuple[str, str], Dict[str, float]]]:
        """Pairs significant by FDR of cross-correlation at best lag.

        Returns list of ((u1,u2), {r, lag_seconds, p, q}). Sorted by |r| desc.
        """
        if self.crosscorr_max.empty or self.crosscorr_qval.empty:
            return []
        qt = self.fdr_alpha if q_threshold is None else q_threshold
        accounts = list(self.crosscorr_max.columns)
        out: List[Tuple[Tuple[str, str], Dict[str, float]]] = []
        for i in range(len(accounts)):
            for j in range(i + 1, len(accounts)):
                r = float(self.crosscorr_max.iat[i, j])
                q = float(self.crosscorr_qval.iat[i, j])
                if not np.isfinite(r) or np.isnan(q) or q > qt or abs(r) < min_abs_corr:
                    continue
                lag_s = (
                    float(self.crosscorr_best_lag_seconds.iat[i, j])
                    if not self.crosscorr_best_lag_seconds.empty
                    else 0.0
                )
                p = (
                    float(self.crosscorr_pval.iat[i, j])
                    if not self.crosscorr_pval.empty
                    else np.nan
                )
                out.append(
                    (
                        (accounts[i], accounts[j]),
                        {"r": r, "lag_seconds": lag_s, "p": p, "q": q},
                    )
                )
        out.sort(key=lambda x: abs(x[1]["r"]), reverse=True)
        logger.info(
            f"Found {len(out)} cross-corr significant pairs (q <= {qt})."
        )
        return out

    def build_correlation_graph(self, threshold: Optional[float] = None) -> nx.Graph:
        """
        Creates a NetworkX graph based on significant account correlations.

        Nodes represent accounts, and edges represent significant correlations,
        weighted by the correlation coefficient. Community detection (Louvain)
        is applied if edges exist.

        Args:
            threshold: The correlation threshold for including an edge. If None,
                       the instance\'s default_correlation_threshold is used.

        Returns:
            A NetworkX graph. Nodes will have a \'community\' attribute.
        """
        current_threshold: float = (
            threshold if threshold is not None else self.default_correlation_threshold
        )

        graph = nx.Graph()
        if self.df_resampled.empty or not self.account_list:
            logger.warning("Cannot build graph: No resampled data or account list.")
            return graph

        for account in self.account_list:
            graph.add_node(account)

        significant_pairs = self.get_significant_pairs(current_threshold)

        for pair_info in significant_pairs:
            (account1, account2), weight = pair_info
            # Ensure nodes exist (should be guaranteed by prior loop)
            if graph.has_node(account1) and graph.has_node(account2):
                graph.add_edge(account1, account2, weight=float(weight))

        if not graph.edges():
            logger.info(
                "Correlation graph built, but no edges found with threshold %.2f.",
                abs(current_threshold),
            )
        else:
            logger.info(
                "Correlation graph built with %s nodes and %s edges (threshold %.2f).",
                graph.number_of_nodes(),
                graph.number_of_edges(),
                abs(current_threshold),
            )

        self._assign_communities(graph)
        return graph

    def build_combined_graph(
        self,
        corr_threshold: Optional[float] = None,
        jaccard_threshold: Optional[float] = None,
        qval_threshold: Optional[float] = None,
        weight_alpha: float = 0.6,  # weight for correlation component
        weight_beta: float = 0.4,  # weight for jaccard component
        fdr_method: str = "bh",
        use_runtime_xcorr: bool = True,
    ) -> nx.Graph:
        """Build graph using combined evidence from correlation, cross-correlation, and Jaccard.

        Edge inclusion if any of:
        - |corr| >= corr_threshold
        - qval(best-lag) <= qval_threshold (uses cross-correlation)
        - jaccard >= jaccard_threshold

        Edge weight = weight_alpha * max(|corr|, |crosscorr|) + weight_beta * jaccard.
        """
        ct = (
            self.default_correlation_threshold
            if corr_threshold is None
            else corr_threshold
        )
        jt = (
            self.default_jaccard_threshold
            if jaccard_threshold is None
            else jaccard_threshold
        )
        qt = self.fdr_alpha if qval_threshold is None else qval_threshold

        graph = nx.Graph()
        if not self.account_list:
            return graph
        for u in self.account_list:
            graph.add_node(u)

        accounts = list(self.account_list)
        # choose matrices
        corr_mat = self.compute_correlation_matrix(method=self.corr_method)
        jacc_mat = self.get_jaccard_matrix()
        if use_runtime_xcorr:
            xr_mat, _lag, _pv, q_mat = self.compute_crosscorr_with_lag(
                method=self.corr_method, fdr_method=fdr_method
            )
        else:
            xr_mat, q_mat = self.crosscorr_max, self.crosscorr_qval
        for i in range(len(accounts)):
            for j in range(i + 1, len(accounts)):
                u, v = accounts[i], accounts[j]
                corr = (
                    float(corr_mat.get(u, pd.Series()).get(v, np.nan))
                    if not corr_mat.empty
                    else np.nan
                )
                jacc = (
                    float(jacc_mat.get(u, pd.Series()).get(v, np.nan))
                    if not jacc_mat.empty
                    else np.nan
                )
                xr = (
                    float(xr_mat.get(u, pd.Series()).get(v, np.nan))
                    if not xr_mat.empty
                    else np.nan
                )
                qv = (
                    float(q_mat.get(u, pd.Series()).get(v, np.nan))
                    if not q_mat.empty
                    else np.nan
                )

                include = False
                if not np.isnan(corr) and abs(corr) >= ct:
                    include = True
                if not np.isnan(qv) and qv <= qt and not np.isnan(xr):
                    include = True
                if not np.isnan(jacc) and jacc >= jt:
                    include = True

                if include:
                    corr_like = max(
                        abs(corr) if not np.isnan(corr) else 0.0,
                        abs(xr) if not np.isnan(xr) else 0.0,
                    )
                    j_like = jacc if not np.isnan(jacc) else 0.0
                    weight = weight_alpha * corr_like + weight_beta * j_like
                    graph.add_edge(
                        u,
                        v,
                        weight=float(weight),
                        corr=float(corr) if not np.isnan(corr) else None,
                        crosscorr=float(xr) if not np.isnan(xr) else None,
                        qval=float(qv) if not np.isnan(qv) else None,
                        jaccard=float(j_like) if j_like else 0.0,
                    )

        self._assign_communities(graph)
        if graph.number_of_edges() > 0 and community_louvain is not None:
            # modularity significance vs degree-preserving null
            try:
                Q_obs, p_mod = self.modularity_significance(
                    graph, B=200, random_state=42
                )
                graph.graph["Q_obs"] = float(Q_obs)
                graph.graph["p_mod"] = float(p_mod)
                graph.graph["modularity_null"] = "uniform_degree_topology_and_weight_placement"
                logger.info("Modularity Q=%.3f, p_mod=%.3f", Q_obs, p_mod)
            except Exception as e:
                graph.graph["modularity_unavailable"] = str(e)
                logger.warning("Modularity significance skipped: %s", e)
        return graph

    def _assign_communities(self, graph: nx.Graph) -> None:
        """Set a 'community' node attribute (Louvain) on the graph in place.

        Without edges every node gets community 0. If the optional
        python-louvain package is missing, a warning is logged and the
        attribute is left unset; `get_communities` then raises ImportError.
        """
        if graph.number_of_edges() == 0:
            nx.set_node_attributes(graph, {n: 0 for n in graph.nodes()}, "community")
            return
        if community_louvain is None:
            logger.warning(_LOUVAIN_MESSAGE)
            return
        try:
            partition: Dict[str, int] = community_louvain.best_partition(
                graph, weight="weight", random_state=42
            )
            nx.set_node_attributes(graph, partition, "community")
            logger.info(
                "Community detection applied. Found %s communities.",
                len(set(partition.values())),
            )
        except Exception as e:
            logger.error("Error during community detection: %s", e)

    @staticmethod
    def _part_to_communities(part: Dict[str, int]) -> List[List[str]]:
        """Delegates to GraphBuilder._part_to_communities."""
        return GraphBuilder._part_to_communities(part)

    def modularity_significance(
        self, G: nx.Graph, B: int = 500, random_state: Optional[int] = None
    ) -> Tuple[float, float]:
        """Delegates to GraphBuilder.modularity_significance.

        Raises ImportError if python-louvain is not installed.
        """
        if community_louvain is None:
            raise ImportError(_LOUVAIN_MESSAGE)
        builder = GraphBuilder(accounts=self.account_list, fdr_alpha=self.fdr_alpha)
        return builder.modularity_significance(G, B=B, random_state=random_state)

    def get_communities(self, graph: nx.Graph | None = None) -> Dict[int, List[str]]:
        """
        Extracts communities from a graph.

        The graph should have a \'community\' attribute for each node, typically
        set by `build_correlation_graph`.

        Args:
            graph: A NetworkX graph. If None, `build_correlation_graph` is called
                   internally using the instance\'s default threshold.

        Returns:
            A dictionary where keys are community IDs (int) and values are lists
            of account names (str) in that community. Sorted by community size
            (descending) and then by community ID.
        """
        if community_louvain is None:
            raise ImportError(_LOUVAIN_MESSAGE)
        target_graph: nx.Graph
        if graph is None:
            target_graph = self.build_correlation_graph(
                threshold=self.default_correlation_threshold
            )
        else:
            target_graph = graph

        if not target_graph or not target_graph.nodes():
            logger.warning(
                "Graph is empty or has no nodes. Cannot extract communities."
            )
            return {}

        communities: Dict[int, List[str]] = defaultdict(list)
        for node, data in target_graph.nodes(data=True):
            community_id = data.get("community")
            if community_id is not None:
                communities[community_id].append(node)
            else:
                # Should not happen if graph built by this class
                communities[-1].append(node)  # Unclassified

        # Sort communities by size (desc) then ID (asc for tie-breaking)
        sorted_communities_list = sorted(
            communities.items(),
            key=lambda item: (len(item[1]), item[0]),
            reverse=True,
        )
        return dict(sorted_communities_list)


    def _overlap_matrix(self, metric: str) -> pd.DataFrame:
        if self.df_resampled.empty or len(self.account_list) < 2:
            return pd.DataFrame()
        counts = binary_counts(self.df_resampled.to_numpy(dtype=float))
        return self._frame(overlap_score(counts, metric))

    def _calculate_jaccard_indices(self) -> pd.DataFrame:
        """Jaccard on jointly usable bins; absent support remains NaN."""
        return self._overlap_matrix("jaccard")

    def _binary_frame(self) -> pd.DataFrame:
        if self.df_resampled.empty:
            return pd.DataFrame()
        values = self.df_resampled.to_numpy(dtype=float)
        binary = np.where(np.isfinite(values), (values != 0).astype(float), np.nan)
        return pd.DataFrame(binary, index=self.df_resampled.index,
                            columns=self.df_resampled.columns)

    def get_observation_counts(self, *, recorded: bool = False) -> pd.DataFrame:
        """Joint bin counts before imputation (recorded=True) or after policy.

        A recorded bin contains at least one recorded sample in each series;
        a partially observed bucket remains a recorded subtotal.
        """
        mask = self._recorded_mask if recorded else self.df_resampled.notna()
        values = mask.to_numpy(dtype=float)
        return self._frame(values.T @ values)

    def jaccard_perm_pvals(
        self, perms: int = 100, fdr_method: str = "by", random_state: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Legacy tuple view of jaccard_perm_result with the same seeded draws."""
        perms = validate_integer(perms, "perms")
        validate_fdr_method(fdr_method)
        if (perms <= 0 or self.df_resampled.empty or len(self.account_list) < 2
                or len(self.df_resampled) < _MIN_JACCARD_PERM_BINS):
            return pd.DataFrame(), pd.DataFrame()
        result = self.jaccard_perm_result(perms=perms, fdr_method=fdr_method, random_state=random_state)
        return result.pvalues, result.qvalues

    def jaccard_perm_result(
        self, *, perms: int = 100, fdr_method: str = "by", random_state: Optional[int] = None,
        backend: str = "python",
    ) -> PairwiseResult:
        """Jaccard circular-shift inference and owned, same-run graph evidence.

        Rotate the earlier input column. Repeated sampled shifts retain their
        full multiplicity. Missing columns are untested; complete idle/active
        pairs have p=1 and complete idle/idle pairs remain undefined.
        Use backend="rust" to require the optional packed shift kernel. The
        default Python path retains the original NumPy implementation.
        """
        self._validate_result_axes()
        perms = validate_integer(perms, "perms", minimum=1)
        fdr_method = validate_fdr_method(fdr_method)
        values = self.df_resampled.to_numpy(dtype=float)
        T, n = values.shape
        if backend not in ("python", "rust"):
            raise ValueError("backend must be 'python' or 'rust'")
        execution = {}
        if backend == "rust":
            from coactivity import native

            execution = {"native_version": native._prepare_jaccard(values, perms)}
        joint = binary_counts(values)
        statistic = overlap_score(joint, "jaccard")
        shifts, multiplicities, seed = sample_circular_shifts(max(T, 1), perms, random_state)
        if T == 0:
            shifts, multiplicities = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        pair_count = n * (n - 1) // 2
        counts = np.zeros(pair_count, dtype=np.int64)
        eligible = np.zeros(pair_count, dtype=bool)
        if T >= _MIN_JACCARD_PERM_BINS and n >= 2:
            if backend == "rust":
                counts, eligible = native.jaccard_permutation_counts(
                    values, shifts, multiplicities, backend="rust"
                )
            else:
                counts, eligible = jaccard_permutation_counts(values, shifts, multiplicities)
        p, q = self._pq_from_counts(counts, eligible, perms, fdr_method)
        implementation = "rust_packed" if backend == "rust" else "serial_gemm"
        metadata = self._run_metadata(
            statistic="jaccard", pvalues=p, draws=perms, shifts=shifts,
            multiplicities=multiplicities, effective_seed=seed, fdr_method=fdr_method,
            shifted_side="earlier_column_in_input_order", ewma_alpha=None,
            eligibility="complete_resampled_columns_and_positive_activity_union",
            minimum_time_bins=_MIN_JACCARD_PERM_BINS,
            backend=implementation if eligible.any() else "not_run",
            workers=1 if eligible.any() else 0, **execution)
        return PairwiseResult(
            statistic=self._frame(statistic), pvalues=self._frame(p), qvalues=self._frame(q),
            support=self._frame(joint.support), observed_support=self.get_observation_counts(recorded=True),
            metadata=metadata)

    def mcc_matrix(self) -> pd.DataFrame:
        """Matthews correlation on jointly usable bins."""
        return self._overlap_matrix("mcc")

    def kappa_matrix(self) -> pd.DataFrame:
        """Cohen's kappa on jointly usable bins."""
        return self._overlap_matrix("kappa")

    def ochiai_matrix(self) -> pd.DataFrame:
        """Ochiai similarity on jointly usable bins."""
        return self._overlap_matrix("ochiai")

    def overlap_matrix(self) -> pd.DataFrame:
        """Overlap coefficient on jointly usable bins."""
        return self._overlap_matrix("overlap")

    # ---- Event Synchronization Index (ESI) ----
    def event_sync_index(self, tau_seconds: int = 120) -> pd.DataFrame:
        self._nonnegative_duration(tau_seconds, "tau_seconds")
        if self.df_resampled.empty or self.resample_seconds is None:
            return pd.DataFrame()
        accounts = self.account_list
        dfb = self._binary_frame()
        complete = dfb.notna().all(axis=0).to_numpy(dtype=bool)
        ev_idx: Dict[str, np.ndarray] = {}
        for u in accounts:
            s = dfb[u].values
            starts = np.where((s[1:] > s[:-1]))[0] + 1
            ev_idx[u] = starts
        tau_steps = self._duration_steps(tau_seconds, "tau_seconds")
        n = len(accounts)
        out = np.full((n, n), np.nan, dtype=float)
        for i, u in enumerate(accounts):
            A = ev_idx[u]
            for j in range(i, n):
                if not complete[i] or not complete[j]:
                    continue
                v = accounts[j]
                B = ev_idx[v]
                if len(A) == 0 or len(B) == 0:
                    out[i, j] = out[j, i] = 0.0
                    continue
                ai, bi = 0, 0
                matches = 0
                while ai < len(A) and bi < len(B):
                    da = A[ai]
                    db = B[bi]
                    if abs(da - db) <= tau_steps:
                        matches += 1
                        ai += 1
                        bi += 1
                    elif da < db:
                        ai += 1
                    else:
                        bi += 1
                val = matches / float(np.sqrt(max(len(A), 1) * max(len(B), 1)))
                out[i, j] = out[j, i] = float(val)
        return self._frame(out)

    def event_sync_index_perm_pvals(
        self,
        tau_seconds: int = 120,
        perms: int = 200,
        random_state: Optional[int] = None,
        fdr_method: str = "by",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Exploratory ESI reference scores from shifting extracted onsets.

        Returns legacy (pvals, qvals), with NaN diagonals. Onsets are extracted
        after first-bin censoring, which need not commute with raw activity
        rotation. Raw circular invariance therefore does not establish valid
        p-values or FDR control for this reference. Use the Jaccard or lag
        result methods for the documented finite-circle inference contract.
        """
        perms = validate_integer(perms, "perms")
        fdr_method = validate_fdr_method(fdr_method)
        self._nonnegative_duration(tau_seconds, "tau_seconds")
        if perms <= 0:
            return pd.DataFrame(), pd.DataFrame()
        E = self.event_sync_index(tau_seconds=tau_seconds)
        if E is None or E.empty:
            return pd.DataFrame(), pd.DataFrame()
        accounts = list(E.columns)
        n = len(accounts)
        dfb = self._binary_frame()
        if dfb is None or dfb.empty:
            return pd.DataFrame(), pd.DataFrame()
        ev_idx = {}
        for u in accounts:
            s = dfb[u].values
            ev_idx[u] = np.where((s[1:] > s[:-1]))[0] + 1
        tau_steps = self._duration_steps(tau_seconds, "tau_seconds")
        rng = np.random.default_rng(random_state)
        P = np.full((n, n), np.nan, dtype=float)
        T = len(self.df_resampled.index)
        for i in range(n):
            for j in range(i + 1, n):
                if not np.isfinite(E.iat[i, j]):
                    continue
                A = ev_idx[accounts[i]]
                B = ev_idx[accounts[j]]
                if len(A) == 0 or len(B) == 0:
                    continue
                # observed ESI
                ai = bi = 0
                matches = 0
                while ai < len(A) and bi < len(B):
                    da = A[ai]
                    db = B[bi]
                    if abs(da - db) <= tau_steps:
                        matches += 1
                        ai += 1
                        bi += 1
                    elif da < db:
                        ai += 1
                    else:
                        bi += 1
                obs = matches / float(np.sqrt(max(len(A), 1) * max(len(B), 1)))
                ge = 0
                for _ in range(int(perms)):
                    sft = int(rng.integers(0, T))
                    B_s = (B + sft) % T
                    B_s.sort()
                    ai = bi = 0
                    matches_b = 0
                    while ai < len(A) and bi < len(B_s):
                        da = A[ai]
                        db = B_s[bi]
                        if abs(da - db) <= tau_steps:
                            matches_b += 1
                            ai += 1
                            bi += 1
                        elif da < db:
                            ai += 1
                        else:
                            bi += 1
                    val = matches_b / float(np.sqrt(max(len(A), 1) * max(len(B_s), 1)))
                    if val >= obs:
                        ge += 1
                p = (ge + 1.0) / float(perms + 1.0)
                P[i, j] = P[j, i] = p
        iu = np.triu_indices(n, k=1)
        pvec = P[iu]
        qvec = adjust_fdr(pvec, fdr_method)
        Q = np.full_like(P, np.nan, dtype=float)
        Q[iu] = qvec
        Q[iu[1], iu[0]] = qvec
        np.fill_diagonal(P, np.nan)
        np.fill_diagonal(Q, np.nan)
        outp = self._frame(P)
        outq = self._frame(Q)
        return (outp, outq)

    def get_jaccard_matrix(self) -> pd.DataFrame:
        """
        Retrieves the calculated Jaccard index matrix.

        Returns:
            A pandas DataFrame with account-to-account Jaccard indices.
        """
        return self.jaccard_matrix

    def get_significant_jaccard_pairs(
        self, threshold: Optional[float] = None
    ) -> List[Tuple[Tuple[str, str], float]]:
        """
        Identifies pairs of accounts with Jaccard index above a given threshold.

        Args:
            threshold: The Jaccard index threshold. If None, the
                       instance's default_jaccard_threshold is used.

        Returns:
            A list of tuples, where each tuple contains:
            ((account1, account2), jaccard_index).
            The list is sorted by the Jaccard index in descending order.
        """
        current_threshold: float = (
            threshold if threshold is not None else self.default_jaccard_threshold
        )

        if self.jaccard_matrix.empty:
            return []

        significant_pairs: List[Tuple[Tuple[str, str], float]] = []
        columns: List[str] = self.jaccard_matrix.columns.tolist()

        # Iterate over the upper triangle of the matrix
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                account1: str = columns[i]
                account2: str = columns[j]
                jaccard_value: float = self.jaccard_matrix.iloc[i, j]

                if jaccard_value >= current_threshold:
                    significant_pairs.append(((account1, account2), jaccard_value))

        significant_pairs.sort(key=lambda x: x[1], reverse=True)
        logger.info(
            "Found %s significant Jaccard pairs with threshold >= %.2f",
            len(significant_pairs),
            current_threshold,
        )
        return significant_pairs
