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
from coactivity.core.stats_utils import bh_fdr, by_fdr

from scipy.stats import t as student_t

try:
    from scipy.stats import ConstantInputWarning
except ImportError:  # older SciPy

    class ConstantInputWarning(Warning):  # type: ignore[no-redef]
        pass


import logging
import os
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import shared_memory


def _pairwise_pearson(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Correlate overlapping columns; undefined inputs remain NaN.

    Shift before centering to avoid subtracting nearly equal raw moments.
    Scaling each centered column before its norm prevents variance products
    from overflowing or underflowing. Identical fractional values subtract
    to exact zero, so a constant column cannot acquire a spurious correlation.
    """
    if X.shape[0] < 3:
        return np.full((X.shape[1], Y.shape[1]), np.nan, dtype=float)

    def normalized_columns(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        with np.errstate(invalid="ignore", over="ignore"):
            centered = values - values[0]
            centered -= centered.mean(axis=0)
            scale = np.max(np.abs(centered), axis=0)
        valid = np.isfinite(centered).all(axis=0) & (scale > 0)
        normalized = np.zeros_like(centered, dtype=float)
        np.divide(centered, scale, out=normalized, where=valid)
        norm = np.sqrt(np.einsum("ij,ij->j", normalized, normalized))
        np.divide(normalized, norm, out=normalized, where=valid)
        return normalized, valid

    nx, valid_x = normalized_columns(X)
    ny, valid_y = normalized_columns(Y)
    result = np.clip(nx.T @ ny, -1.0, 1.0)
    result[~valid_x, :] = np.nan
    result[:, ~valid_y] = np.nan
    return result


def _xcorr_perm_worker_batch(
    arr: np.ndarray,
    T: int,
    n: int,
    max_lag_steps: int,
    obs_max: np.ndarray,
    batch_shifts: np.ndarray,
) -> np.ndarray:
    """
    Process worker: compute greater-equal counts for a batch of circular shifts.

    Args:
        arr: Ranked (Spearman) or raw (Pearson) T×n matrix.
        T: Number of timesteps.
        n: Number of accounts (columns).
        max_lag_steps: Max lag in steps for search window.
        obs_max: Observed max |r| per pair matrix.
        batch_shifts: Vector of circular shifts to test.

    Returns:
        np.ndarray: Symmetric GE-counts increment (n×n) for this batch.
    """
    iu_local = np.triu_indices(n, k=1)
    ge = np.zeros((n, n), dtype=float)
    for s in batch_shifts:
        Yshift = np.roll(arr, int(s), axis=0)
        best_abs = np.full((n, n), -1.0, dtype=float)
        for k in range(-max_lag_steps, max_lag_steps + 1):
            # k is the lag in steps. We extract overlapping windows X and Y.
            # L is the overlap length between these windows.
            if k == 0:
                L = T
                X = arr
                Y = Yshift
            elif k > 0:
                L = T - k
                if L < 3:
                    continue
                X = arr[k:, :]
                Y = Yshift[:L, :]
            else:
                kk = -k
                L = T - kk
                if L < 3:
                    continue
                X = arr[:L, :]
                Y = Yshift[kk:, :]
            R = _pairwise_pearson(X, Y)
            R_abs = np.abs(R)
            mask = R_abs[iu_local] > best_abs[iu_local]
            if np.any(mask):
                best_abs[iu_local] = np.where(mask, R_abs[iu_local], best_abs[iu_local])
        ge_mask = best_abs[iu_local] >= obs_max[iu_local]
        if np.any(ge_mask):
            ii = iu_local[0][ge_mask]
            jj = iu_local[1][ge_mask]
            ge[ii, jj] += 1.0
            ge[jj, ii] += 1.0
    return ge


# ---- Shared memory helpers for permutation workers ----
_SHM_ARR_NAME: str | None = None
_SHM_ARR_SHAPE: Tuple[int, int] | None = None
_SHM_ARR_DTYPE: str | None = None
_SHM_ARR_CACHE = threading.local()


def _init_worker_shm(name: str, shape: Tuple[int, int], dtype_str: str) -> None:
    global _SHM_ARR_NAME, _SHM_ARR_SHAPE, _SHM_ARR_DTYPE
    _SHM_ARR_NAME = name
    _SHM_ARR_SHAPE = shape
    _SHM_ARR_DTYPE = dtype_str
    _SHM_ARR_CACHE.arr = None


def _get_shm_array() -> np.ndarray:
    if getattr(_SHM_ARR_CACHE, "arr", None) is not None:
        return _SHM_ARR_CACHE.arr  # type: ignore
    assert _SHM_ARR_NAME and _SHM_ARR_SHAPE and _SHM_ARR_DTYPE
    shm = shared_memory.SharedMemory(name=_SHM_ARR_NAME)
    arr = np.ndarray(_SHM_ARR_SHAPE, dtype=np.dtype(_SHM_ARR_DTYPE), buffer=shm.buf)
    _SHM_ARR_CACHE.arr = arr
    return arr


def _xcorr_perm_worker_batch_shm(
    T: int,
    n: int,
    max_lag_steps: int,
    obs_max: np.ndarray,
    batch_shifts: np.ndarray,
) -> np.ndarray:
    arr = _get_shm_array()
    return _xcorr_perm_worker_batch(arr, T, n, max_lag_steps, obs_max, batch_shifts)


try:
    import community.community_louvain as community_louvain
except ImportError:  # optional dependency: python-louvain
    community_louvain = None  # type: ignore

_LOUVAIN_MESSAGE = (
    "Community detection needs the optional package python-louvain. "
    "Install the package with the [community] extra."
)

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
        self.max_lag_minutes: int = max(0, int(max_lag_minutes))
        self.corr_method: str = corr_method
        self.fdr_alpha: float = float(fdr_alpha)
        self.fill_missing: str = (fill_missing or "zero").lower()
        if self.fill_missing not in ("zero", "ffill", "nan"):
            self.fill_missing = "zero"
        self.resample_agg: str = (resample_agg or "max").lower()
        if self.resample_agg not in ("max", "mean", "sum", "any"):
            self.resample_agg = "max"

        if activity_df.empty:
            logger.warning(
                "TemporalAnalyzer initialized with an empty DataFrame."
            )
            self.df_resampled = pd.DataFrame()
            self.df_for_corr = pd.DataFrame()
            self.correlation_matrix = pd.DataFrame()
            self.jaccard_matrix = pd.DataFrame()  # Initialize empty
            # Initialize cross-correlation related placeholders to avoid attribute errors
            self.crosscorr_max = pd.DataFrame()
            self.crosscorr_best_lag_seconds = pd.DataFrame()
            self.crosscorr_pval = pd.DataFrame()
            self.crosscorr_qval = pd.DataFrame()
            self.account_list = []
            return

        self.account_list = activity_df.columns.tolist()
        activity_df_numeric: pd.DataFrame = activity_df.astype(float)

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
        df_rs = activity_df_numeric.resample(resample_period).agg(agg)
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
        return out

    def _infer_resample_offset_and_seconds(self) -> None:
        """
        Infers and caches the resample offset and seconds for downstream use.
        """
        if self.df_resampled.empty:
            self.resample_offset = None
            self.resample_seconds = None
            return

        freq_offset: pd.DateOffset | None = self.df_resampled.index.freq
        if freq_offset is None:
            inferred = pd.infer_freq(self.df_resampled.index)
            if inferred:
                try:
                    freq_offset = pd.tseries.frequencies.to_offset(inferred)
                except Exception:
                    freq_offset = None

        if freq_offset is None:
            # Fallback 1 minute step if not inferable
            freq_offset = pd.Timedelta(minutes=1)
            logger.warning(
                "Could not infer resample frequency, defaulting to 1 minute."
            )

        self.resample_offset = freq_offset
        # Convert to seconds regardless of offset type
        if hasattr(freq_offset, "nanos"):
            self.resample_seconds = float(getattr(freq_offset, "nanos")) / 1e9
        else:
            self.resample_seconds = pd.to_timedelta(freq_offset).total_seconds()

    def _auto_resample_period(self, idx: pd.Index) -> str:
        """Heuristically choose resample period from timestamp gaps.

        Uses median delta across index; clamps to [60s, 900s]. Returns pandas
        offset alias like '1min', '5min'.
        """
        try:
            if not isinstance(idx, pd.DatetimeIndex) or len(idx) < 3:
                return "1min"
            diffs = np.diff(idx.view("i8"))  # in ns
            if diffs.size == 0:
                return "1min"
            med_ns = np.median(diffs)
            sec = max(60.0, min(900.0, float(med_ns) / 1e9))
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
        self,
        method: str = "spearman",
        max_lag_minutes: int = 15,
        fdr_alpha: float = 0.05,
        fdr_method: str = "by",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Vectorized cross-correlation with lag search and FDR correction.

        What it does:
        - Scans lags (lead/lag in steps) between every pair of accounts.
        - For each lag, computes a full correlation matrix using overlapping
          windows only (to stay fair when shifting).
        - Picks the best absolute correlation and the corresponding lag.
        - Estimates p-values via random circular shifts (permutation idea).
        - Applies FDR to control the expected fraction of false positives.

        Returns:
        - max r: strongest correlation for each pair across lags.
        - best lag (seconds): the lag where this max r happens.
        - p-values: probability the observed or stronger result appears by
          chance under random shifts.
        - q-values: FDR-adjusted p-values (lower means more reliable).
        """
        if self.df_for_corr.empty or len(self.df_for_corr.columns) < 2:
            logger.warning("Not enough data for cross-correlation.")
            empty = pd.DataFrame()
            return empty, empty, empty, empty

        # Ensure resample seconds
        if not self.resample_seconds:
            try:
                inferred = pd.infer_freq(self.df_for_corr.index)
                step = pd.tseries.frequencies.to_offset(inferred)
                seconds = (
                    float(getattr(step, "nanos", pd.to_timedelta(step).value)) / 1e9
                )
                self.resample_seconds = seconds
            except Exception:
                self.resample_seconds = 60.0
            # resample_seconds: the size of one step (bucket) in seconds, used
            # to convert best lag in steps into seconds for human readability.

        arr0 = self.df_for_corr.values.astype(float)
        if method != "pearson":
            try:
                arr = self.df_for_corr.rank(method="average").values.astype(float)
            except Exception:
                arr = arr0
        else:
            arr = arr0

        T, n = arr.shape
        accounts = list(self.df_for_corr.columns)
        K = max(0, int(round((max_lag_minutes * 60.0) / float(self.resample_seconds))))

        best_abs = np.full((n, n), -1.0, dtype=float)
        best_r = np.zeros((n, n), dtype=float)
        best_k = np.zeros((n, n), dtype=int)
        best_L = np.zeros((n, n), dtype=int)

        iu = np.triu_indices(n, k=1)

        # Try all lags from -K to +K. Negative: Y leads X. Positive: X leads Y.
        # We always use overlapping segments only (no padding) to keep fairness.
        for k in range(-K, K + 1):
            if k == 0:
                L = T
                X = arr
                Y = arr
            elif k > 0:
                L = T - k
                if L < 3:
                    continue
                X = arr[k:, :]
                Y = arr[:L, :]
            else:
                kk = -k
                L = T - kk
                if L < 3:
                    continue
                X = arr[:L, :]
                Y = arr[kk:, :]
            R = _pairwise_pearson(X, Y)
            R_abs = np.abs(R[iu])
            mask = np.isfinite(R_abs) & (R_abs > best_abs[iu]) & (L >= 3)
            if np.any(mask):
                idx_i = iu[0][mask]
                idx_j = iu[1][mask]
                best_abs[idx_i, idx_j] = R_abs[mask]
                best_r[idx_i, idx_j] = R[iu][mask]
                best_k[idx_i, idx_j] = k
                best_L[idx_i, idx_j] = L

        # Mirror to full matrix & lags
        # No valid overlapping correlation: keep the pair undefined.
        best_r[iu] = np.where(best_L[iu] >= 3, best_r[iu], np.nan)
        best_r = best_r + best_r.T
        # Build antisymmetric lag matrix explicitly: lag[j,i] = -lag[i,j]
        lag_seconds = np.zeros((n, n), dtype=float)
        lag_vals = best_k[iu] * float(self.resample_seconds)
        lag_seconds[iu] = lag_vals
        lag_seconds[(iu[1], iu[0])] = -lag_vals

        # p-values via t-distribution (approx.)
        pvals = np.full((n, n), np.nan, dtype=float)
        r_vec = best_r[iu]
        L_vec = best_L[iu].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = r_vec * np.sqrt(
                np.maximum(L_vec - 2.0, 1.0)
                / np.maximum(1e-12, 1.0 - r_vec * r_vec)
            )
        df = np.maximum(L_vec - 2.0, 1.0)
        p_vec = 2.0 * student_t.sf(np.abs(t_stat), df)
        # Multiple-lag scan correction (per-pair Bonferroni)
        try:
            lag_count = int(2 * K + 1)
        except Exception:
            lag_count = 1
        if lag_count > 1:
            p_vec = np.minimum(1.0, p_vec * float(lag_count))
        pvals[iu] = p_vec
        pvals[iu[1], iu[0]] = p_vec
        # Use NaN on diagonal to avoid misinterpretation downstream
        np.fill_diagonal(pvals, np.nan)

        pvec = pvals[iu]
        if (fdr_method or "by").lower() == "by":
            qvec = by_fdr(pvec)
        else:
            qvec = bh_fdr(pvec)
        qvals = np.full_like(pvals, np.nan, dtype=float)
        qvals[iu] = qvec
        qvals[iu[1], iu[0]] = qvec
        np.fill_diagonal(qvals, np.nan)

        logger.info(
            "Cross-correlation computed (vectorized) with lag window ±%s min.",
            max_lag_minutes,
        )
        out = (
            pd.DataFrame(best_r, index=accounts, columns=accounts, dtype=float),
            pd.DataFrame(lag_seconds, index=accounts, columns=accounts, dtype=float),
            pd.DataFrame(pvals, index=accounts, columns=accounts, dtype=float),
            pd.DataFrame(qvals, index=accounts, columns=accounts, dtype=float),
        )
        return out

    def compute_crosscorr_with_lag(
        self,
        method: str = "spearman",
        max_lag_minutes: Optional[int] = None,
        fdr_method: str = "bh",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Compute cross-correlation with lag search on demand.

        Mirrors _calculate_cross_correlations_with_lag with a selectable
        lag window and FDR method.
        """
        if self.df_resampled.empty or len(self.df_resampled.columns) < 2:
            empty = pd.DataFrame()
            return empty, empty, empty, empty
        frame = self.df_for_corr
        if frame is None or frame.empty:
            empty = pd.DataFrame()
            return empty, empty, empty, empty
        # Ensure resample seconds
        if not self.resample_seconds:
            try:
                inferred = pd.infer_freq(frame.index)
                step = pd.tseries.frequencies.to_offset(inferred)
                seconds = (
                    float(getattr(step, "nanos", pd.to_timedelta(step).value)) / 1e9
                )
                self.resample_seconds = seconds
            except Exception:
                self.resample_seconds = 60.0


        arr0 = frame.values.astype(float)
        if method != "pearson":
            try:
                arr = frame.rank(method="average").values.astype(float)
            except Exception:
                arr = arr0
        else:
            arr = arr0

        T, n = arr.shape
        accounts = list(frame.columns)
        K = max(
            0,
            int(
                round(
                    (
                        (
                            self.max_lag_minutes
                            if max_lag_minutes is None
                            else max_lag_minutes
                        )
                        * 60.0
                    )
                    / float(self.resample_seconds)
                )
            ),
        )

        best_abs = np.full((n, n), -1.0, dtype=float)
        best_r = np.zeros((n, n), dtype=float)
        best_k = np.zeros((n, n), dtype=int)
        best_L = np.zeros((n, n), dtype=int)
        iu = np.triu_indices(n, k=1)

        for k in range(-K, K + 1):
            if k == 0:
                L = T
                X = arr
                Y = arr
            elif k > 0:
                L = T - k
                if L < 3:
                    continue
                X = arr[k:, :]
                Y = arr[:L, :]
            else:
                kk = -k
                L = T - kk
                if L < 3:
                    continue
                X = arr[:L, :]
                Y = arr[kk:, :]
            R = _pairwise_pearson(X, Y)
            R_abs = np.abs(R[iu])
            mask = np.isfinite(R_abs) & (R_abs > best_abs[iu]) & (L >= 3)
            if np.any(mask):
                idx_i = iu[0][mask]
                idx_j = iu[1][mask]
                best_abs[idx_i, idx_j] = R_abs[mask]
                best_r[idx_i, idx_j] = R[iu][mask]
                best_k[idx_i, idx_j] = k
                best_L[idx_i, idx_j] = L

        # No valid overlapping correlation: keep the pair undefined.
        best_r[iu] = np.where(best_L[iu] >= 3, best_r[iu], np.nan)
        best_r = best_r + best_r.T
        lag_seconds = np.zeros((n, n), dtype=float)
        lag_vals = best_k[iu] * float(self.resample_seconds)
        lag_seconds[iu] = lag_vals
        lag_seconds[(iu[1], iu[0])] = -lag_vals

        pvals = np.full((n, n), np.nan, dtype=float)
        r_vec = best_r[iu]
        L_vec = best_L[iu].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = r_vec * np.sqrt(
                np.maximum(L_vec - 2.0, 1.0)
                / np.maximum(1e-12, 1.0 - r_vec * r_vec)
            )
        df = np.maximum(L_vec - 2.0, 1.0)
        p_vec = 2.0 * student_t.sf(np.abs(t_stat), df)
        # Multiple lag selection correction (per-pair Bonferroni/Šidák)
        # lags tested: 2K+1
        try:
            lag_count = int(2 * K + 1)
        except Exception:
            lag_count = 1
        if lag_count > 1:
            p_vec = np.minimum(1.0, p_vec * float(lag_count))
        pvals[iu] = p_vec
        pvals[iu[1], iu[0]] = p_vec
        np.fill_diagonal(pvals, np.nan)
        pvec = pvals[iu]
        if (fdr_method or "bh").lower() == "by":
            qvec = by_fdr(pvec)
        else:
            qvec = bh_fdr(pvec)
        qvals = np.full_like(pvals, np.nan, dtype=float)
        qvals[iu] = qvec
        qvals[iu[1], iu[0]] = qvec
        np.fill_diagonal(qvals, np.nan)

        out = (
            pd.DataFrame(best_r, index=accounts, columns=accounts, dtype=float),
            pd.DataFrame(lag_seconds, index=accounts, columns=accounts, dtype=float),
            pd.DataFrame(pvals, index=accounts, columns=accounts, dtype=float),
            pd.DataFrame(qvals, index=accounts, columns=accounts, dtype=float),
        )
        return out

    # ---- Permutation p-values for max-lag cross-correlation ----
    def crosscorr_pvals_max_lag_perm(
        self,
        perms: int = 200,
        max_lag_minutes: Optional[int] = None,
        method: str = "spearman",
        random_state: Optional[int] = None,
        n_jobs: Optional[int] = None,
        batch_size: int = 16,
        fdr_method: str = "by",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Compute permutation p-values for the max-|r| across lags statistic for
        each account pair using circular shifts to preserve autocorrelation.

        Returns (pvals_df, qvals_df). For small T or insufficient accounts, returns
        empty DataFrames.
        """
        if self.df_resampled.empty or len(self.df_resampled.columns) < 2:
            return pd.DataFrame(), pd.DataFrame()
        if perms <= 0:
            return pd.DataFrame(), pd.DataFrame()
        accounts = self.account_list
        T = len(self.df_resampled.index)
        if T < 4:
            return pd.DataFrame(), pd.DataFrame()
        max_lag = int(
            self.max_lag_minutes if max_lag_minutes is None else max_lag_minutes
        )
        if max_lag <= 0 or self.resample_seconds is None:
            return pd.DataFrame(), pd.DataFrame()
        max_lag_steps = max(
            0, int(round(max_lag * 60.0 / float(self.resample_seconds)))
        )


        rng = np.random.default_rng(random_state)
        frame = self.df_for_corr.astype(float)
        arr0 = frame.values  # (T, n)
        # Spearman as ranks + Pearson (faster):
        if method != "pearson":
            try:
                arr = frame.rank(method="average").values.astype(float)
            except Exception:
                arr = arr0.astype(float)
        else:
            arr = arr0.astype(float)
        n = arr.shape[1]

        # Use the same ranked input and lag window for the observation and
        # for every circular shift, irrespective of the analyzer's cached defaults.
        observed, _, _, _ = self.compute_crosscorr_with_lag(
            method=method, max_lag_minutes=max_lag
        )
        obs_max = np.abs(observed.to_numpy())

        # Parallel processing of permutations in batches
        shifts = rng.integers(low=0, high=T, size=perms, dtype=np.int64)
        if batch_size < 1:
            batch_size = 16
        batches = [
            shifts[i : i + batch_size] for i in range(0, len(shifts), batch_size)
        ]
        if n_jobs is None:
            cpu = os.cpu_count() or 2
            n_jobs = max(1, min(4, cpu - 1))

        ge_counts = np.zeros((n, n), dtype=float)
        if n_jobs == 1 or len(batches) == 1:
            for b in batches:
                ge_counts += _xcorr_perm_worker_batch(
                    arr, T, n, max_lag_steps, obs_max, b
                )
        else:
            try:
                shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
                try:
                    shm_arr = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
                    shm_arr[:] = arr
                    with ProcessPoolExecutor(
                        max_workers=n_jobs,
                        initializer=_init_worker_shm,
                        initargs=(shm.name, arr.shape, str(arr.dtype)),
                    ) as ex:
                        futures = [
                            ex.submit(
                                _xcorr_perm_worker_batch_shm,
                                T,
                                n,
                                max_lag_steps,
                                obs_max,
                                b,
                            )
                            for b in batches
                        ]
                        counts = np.zeros_like(ge_counts)
                        for f in as_completed(futures):
                            counts += f.result()
                        ge_counts = counts
                finally:
                    try:
                        shm.close()
                        shm.unlink()
                    except Exception:
                        pass
            except Exception:
                # A failed parallel attempt may have completed some batches.
                ge_counts.fill(0)
                for b in batches:
                    ge_counts += _xcorr_perm_worker_batch(
                        arr, T, n, max_lag_steps, obs_max, b
                    )
        pvals = (ge_counts + 1.0) / float(perms + 1)
        # An undefined observed statistic is not a significant permutation result.
        pvals[~np.isfinite(obs_max)] = np.nan
        np.fill_diagonal(pvals, np.nan)
        iu = np.triu_indices(n, k=1)
        pvec = pvals[iu]
        if (fdr_method or "bh").lower() == "by":
            qvec = by_fdr(pvec)
        else:
            qvec = bh_fdr(pvec)
        qvals = np.full_like(pvals, np.nan, dtype=float)
        qvals[iu] = qvec
        qvals[iu[1], iu[0]] = qvec
        np.fill_diagonal(qvals, np.nan)
        out = (
            pd.DataFrame(pvals, index=accounts, columns=accounts, dtype=float),
            pd.DataFrame(qvals, index=accounts, columns=accounts, dtype=float),
        )
        return out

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
        if (fdr_method or "bh").lower() == "by":
            qvec = by_fdr(pvec)
        else:
            qvec = bh_fdr(pvec)
        qvals = np.full_like(pvals, np.nan, dtype=float)
        qvals[iu] = qvec
        qvals[iu[1], iu[0]] = qvec
        np.fill_diagonal(qvals, np.nan)
        out = (
            mat,
            pd.DataFrame(pvals, index=accounts, columns=accounts, dtype=float),
            pd.DataFrame(qvals, index=accounts, columns=accounts, dtype=float),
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
                if np.isnan(q) or q > qt or abs(r) < min_abs_corr:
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
                graph.add_edge(account1, account2, weight=round(weight, 3))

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
                        weight=round(weight, 3),
                        corr=round(corr, 3) if not np.isnan(corr) else None,
                        crosscorr=round(xr, 3) if not np.isnan(xr) else None,
                        qval=round(qv, 3) if not np.isnan(qv) else None,
                        jaccard=round(j_like, 3) if j_like else 0.0,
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
                logger.info("Modularity Q=%.3f, p_mod=%.3f", Q_obs, p_mod)
            except Exception as e:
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


    def _calculate_jaccard_indices(self) -> pd.DataFrame:
        """
        Calculates Jaccard index matrix between accounts' active periods.

        Returns:
            A pandas DataFrame representing the Jaccard index matrix.
        """
        if self.df_resampled.empty or len(self.df_resampled.columns) < 2:
            logger.warning(
                "Not enough data or accounts to calculate Jaccard indices."
            )
            return pd.DataFrame()

        # Convert to binary (0/1) for Jaccard calculation
        df_binary: pd.DataFrame = self.df_resampled.astype(bool).astype(int)

        accounts: pd.Index = df_binary.columns

        # Vectorized pairwise intersection using matrix multiplication
        X: np.ndarray = df_binary.to_numpy(dtype=np.int32, copy=False)
        intersections: np.ndarray = X.T @ X  # shape (U, U)

        # Column sums (active counts per account)
        sums: np.ndarray = X.sum(axis=0, dtype=np.int64)  # shape (U,)
        unions: np.ndarray = sums[:, None] + sums[None, :] - intersections

        # Avoid division by zero; where union==0, set jaccard to 0
        with np.errstate(divide="ignore", invalid="ignore"):
            jaccard_arr: np.ndarray = np.where(unions > 0, intersections / unions, 0.0)

        # Ensure diagonal is exactly 1.0 when a account has any activity, else 0.0
        diag_values = np.where(sums > 0, 1.0, 0.0)
        np.fill_diagonal(jaccard_arr, diag_values)

        jaccard_df = pd.DataFrame(jaccard_arr, index=accounts, columns=accounts, dtype=float)
        logger.info("Jaccard index matrix calculated (vectorized).")
        return jaccard_df

    # ---- Binary metrics: MCC, Cohen's kappa, Ochiai, Overlap ----
    def _binary_frame(self) -> pd.DataFrame:
        if self.df_resampled.empty:
            return pd.DataFrame()
        return self.df_resampled.astype(bool).astype(int)


    def jaccard_perm_pvals(
        self,
        perms: int = 100,
        fdr_method: str = "by",
        random_state: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Permutation p/q-values for Jaccard similarity via circular shifts.

        Shifts one series while holding the other fixed to preserve marginal
        autocorrelation. Returns (pvals, qvals).
        """
        dfb = self._binary_frame()
        if perms <= 0 or dfb is None or dfb.empty or dfb.shape[1] < 2:
            return pd.DataFrame(), pd.DataFrame()
        accounts = list(dfb.columns)
        X = dfb.to_numpy(dtype=np.int32)
        T, n = X.shape
        if T < 3:
            return pd.DataFrame(), pd.DataFrame()

        # observed jaccard
        sums = X.sum(axis=0)
        inter = X.T @ X
        unions = sums[:, None] + sums[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            J_obs = np.where(unions > 0, inter / unions, 0.0)
        rng = np.random.default_rng(random_state)
        iu = np.triu_indices(n, k=1)
        ge = np.zeros(len(iu[0]), dtype=float)
        for _ in range(int(perms)):
            s = int(rng.integers(0, T))
            Xs = np.roll(X, s, axis=0)
            sums_s = Xs.sum(axis=0)
            inter_s = Xs.T @ X
            unions_s = sums_s[:, None] + sums[None, :] - inter_s
            with np.errstate(divide="ignore", invalid="ignore"):
                J_b = np.where(unions_s > 0, inter_s / unions_s, 0.0)
            ge += J_b[iu] >= J_obs[iu]
        pvec = (ge + 1.0) / float(perms + 1)
        pvec[unions[iu] == 0] = np.nan
        pvals = np.full((n, n), np.nan, dtype=float)
        pvals[iu] = pvec
        pvals[iu[1], iu[0]] = pvec
        if (fdr_method or "bh").lower() == "by":
            qvec = by_fdr(pvec)
        else:
            qvec = bh_fdr(pvec)
        qvals = np.full_like(pvals, np.nan, dtype=float)
        qvals[iu] = qvec
        qvals[iu[1], iu[0]] = qvec
        np.fill_diagonal(qvals, np.nan)
        out = (
            pd.DataFrame(pvals, index=accounts, columns=accounts, dtype=float),
            pd.DataFrame(qvals, index=accounts, columns=accounts, dtype=float),
        )
        return out

    def mcc_matrix(self) -> pd.DataFrame:
        dfb = self._binary_frame()
        if dfb.empty or dfb.shape[1] < 2:
            return pd.DataFrame()
        accounts = list(dfb.columns)
        X = dfb.values.astype(np.float64)
        T = X.shape[0]
        c11 = X.T @ X
        a = X.sum(axis=0)
        b = a.copy()
        c10 = a[:, None] - c11
        c01 = b[None, :] - c11
        c00 = T - a[:, None] - b[None, :] + c11
        num = (c11 * c00) - (c10 * c01)
        denom = a[:, None] * b[None, :] * (T - a)[:, None] * (T - b)[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            M = np.where(denom <= 0, 0.0, num / np.sqrt(denom))
        # clamp
        M = np.clip(M, -1.0, 1.0)
        return pd.DataFrame(M, index=accounts, columns=accounts, dtype=float)

    def kappa_matrix(self) -> pd.DataFrame:
        dfb = self._binary_frame()
        if dfb.empty or dfb.shape[1] < 2:
            return pd.DataFrame()
        accounts = list(dfb.columns)
        X = dfb.values.astype(np.float64)
        T = X.shape[0]
        c11 = X.T @ X
        a = X.sum(axis=0)
        b = a.copy()
        c00 = T - a[:, None] - b[None, :] + c11
        p_o = (c11 + c00) / float(T)
        p_e = ((a / T)[:, None] * (b / T)[None, :]) + (
            ((T - a) / T)[:, None] * ((T - b) / T)[None, :]
        )
        denom = 1.0 - p_e
        with np.errstate(divide="ignore", invalid="ignore"):
            K = np.where(np.abs(denom) < 1e-12, 0.0, (p_o - p_e) / denom)
        return pd.DataFrame(K, index=accounts, columns=accounts, dtype=float)

    def ochiai_matrix(self) -> pd.DataFrame:
        dfb = self._binary_frame()
        if dfb.empty or dfb.shape[1] < 2:
            return pd.DataFrame()
        accounts = list(dfb.columns)
        X = dfb.values.astype(np.float64)
        c11 = X.T @ X
        a = X.sum(axis=0)
        denom = np.sqrt(np.outer(a, a))
        with np.errstate(divide="ignore", invalid="ignore"):
            V = np.where(denom > 0, c11 / denom, 0.0)
        return pd.DataFrame(V, index=accounts, columns=accounts, dtype=float)

    def overlap_matrix(self) -> pd.DataFrame:
        dfb = self._binary_frame()
        if dfb.empty or dfb.shape[1] < 2:
            return pd.DataFrame()
        accounts = list(dfb.columns)
        X = dfb.values.astype(np.float64)
        c11 = X.T @ X
        a = X.sum(axis=0)
        denom = np.minimum(a[:, None], a[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            V = np.where(denom > 0, c11 / denom, 0.0)
        return pd.DataFrame(V, index=accounts, columns=accounts, dtype=float)

    # ---- Event Synchronization Index (ESI) ----
    def event_sync_index(self, tau_seconds: int = 120) -> pd.DataFrame:
        if self.df_resampled.empty or self.resample_seconds is None:
            return pd.DataFrame()
        accounts = self.account_list
        dfb = self._binary_frame()
        ev_idx: Dict[str, np.ndarray] = {}
        for u in accounts:
            s = dfb[u].values
            starts = np.where((s[1:] > s[:-1]))[0] + 1
            ev_idx[u] = starts
        tau_steps = max(0, int(round(tau_seconds / float(self.resample_seconds))))
        n = len(accounts)
        out = np.full((n, n), np.nan, dtype=float)
        for i, u in enumerate(accounts):
            A = ev_idx[u]
            for j in range(i, n):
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
        return pd.DataFrame(out, index=accounts, columns=accounts, dtype=float)

    def event_sync_index_perm_pvals(
        self,
        tau_seconds: int = 120,
        perms: int = 200,
        random_state: Optional[int] = None,
        fdr_method: str = "by",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Permutation p/q-values for ESI via circular shift of one series.

        Returns (pvals, qvals). Diagonals are NaN.
        """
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
        tau_steps = max(
            0, int(round(tau_seconds / float(self.resample_seconds or 60.0)))
        )
        rng = np.random.default_rng(random_state)
        P = np.full((n, n), np.nan, dtype=float)
        T = len(self.df_resampled.index)
        for i in range(n):
            for j in range(i + 1, n):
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
        qvec = (
            by_fdr(pvec)
            if (fdr_method or "by").lower() == "by"
            else bh_fdr(pvec)
        )
        Q = np.full_like(P, np.nan, dtype=float)
        Q[iu] = qvec
        Q[iu[1], iu[0]] = qvec
        np.fill_diagonal(P, np.nan)
        np.fill_diagonal(Q, np.nan)
        outp = pd.DataFrame(P, index=accounts, columns=accounts, dtype=float)
        outq = pd.DataFrame(Q, index=accounts, columns=accounts, dtype=float)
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
