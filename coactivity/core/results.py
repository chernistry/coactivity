"""Same-run evidence from pairwise permutation tests."""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from types import MappingProxyType
from typing import Any, Optional

import networkx as nx
import numpy as np
import pandas as pd


class _FrozenList(tuple):
    """Keep track of sequences that started as mutable lists."""

    __slots__ = ()


def _axis_labels(axis: pd.Index) -> tuple:
    labels = tuple(axis)
    for label in labels:
        if pd.api.types.is_scalar(label) and pd.isna(label):
            raise ValueError("result labels must be nonmissing")
    try:
        unique = len(set(labels)) == len(labels)
    except TypeError as exc:
        raise ValueError("result labels must be hashable") from exc
    if not unique:
        raise ValueError("result labels must be unique")
    return labels


def _matrix_values(frame: pd.DataFrame, labels: tuple, name: str) -> np.ndarray:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a DataFrame")
    if _axis_labels(frame.index) != labels or _axis_labels(frame.columns) != labels:
        raise ValueError(f"{name} must be square and aligned with statistic")
    if any(
        not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_complex_dtype(dtype)
        for dtype in frame.dtypes
    ):
        raise ValueError(f"{name} must contain real numbers")
    values = frame.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    if np.isinf(values).any():
        raise ValueError(f"{name} must contain only finite values or NaN")
    values.setflags(write=False)
    return values


def _freeze_metadata(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({
            _freeze_metadata(key): _freeze_metadata(item)
            for key, item in value.items()
        })
    if isinstance(value, np.ndarray):
        return _freeze_metadata(value.tolist())
    if isinstance(value, list):
        return _FrozenList(_freeze_metadata(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_metadata(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_metadata(item) for item in value)
    if isinstance(value, np.void):
        return _freeze_metadata(value.item())
    if isinstance(value, bytearray):
        return bytes(value)
    if value is None or type(value) in (str, bytes, bool, int, float, complex):
        return value
    if isinstance(value, np.generic):
        return value
    raise TypeError(f"unsupported metadata value type: {type(value).__name__}")


def _mutable_metadata(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _mutable_metadata(item) for key, item in value.items()}
    if isinstance(value, _FrozenList):
        return [_mutable_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_mutable_metadata(item) for item in value)
    if isinstance(value, frozenset):
        return set(value)
    return value


class PairwiseResult:
    """Snapshot of the tested statistic, inference and diagnostics for one run.

    Matrix properties return independent DataFrames. Provenance is recursively
    read-only, with sequences stored as tuples and sets stored as frozensets.
    """

    def __init__(
        self,
        *,
        statistic: pd.DataFrame,
        pvalues: pd.DataFrame,
        qvalues: pd.DataFrame,
        support: pd.DataFrame,
        metadata: Mapping,
        correlation: Optional[pd.DataFrame] = None,
        lag_seconds: Optional[pd.DataFrame] = None,
        observed_support: Optional[pd.DataFrame] = None,
    ) -> None:
        if not isinstance(statistic, pd.DataFrame):
            raise TypeError("statistic must be a DataFrame")
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping")

        self._labels = _axis_labels(statistic.columns)
        self._axis_dtype = (
            object if isinstance(statistic.columns, pd.CategoricalIndex)
            else statistic.columns.dtype
        )
        self._row_name = statistic.index.name
        self._column_name = statistic.columns.name

        self._statistic = _matrix_values(statistic, self._labels, "statistic")
        self._pvalues = _matrix_values(pvalues, self._labels, "pvalues")
        self._qvalues = _matrix_values(qvalues, self._labels, "qvalues")
        self._support = _matrix_values(support, self._labels, "support")
        self._correlation = (
            None if correlation is None
            else _matrix_values(correlation, self._labels, "correlation")
        )
        self._lag_seconds = (
            None if lag_seconds is None
            else _matrix_values(lag_seconds, self._labels, "lag_seconds")
        )
        self._observed_support = (
            None if observed_support is None
            else _matrix_values(observed_support, self._labels, "observed_support")
        )

        for name, matrix in (
            ("statistic", self._statistic), ("pvalues", self._pvalues),
            ("qvalues", self._qvalues),
        ):
            if not np.array_equal(matrix, matrix.T, equal_nan=True):
                raise ValueError(f"{name} must be symmetric")
        for name, matrix in (("pvalues", self._pvalues), ("qvalues", self._qvalues)):
            if np.any((matrix < 0) | (matrix > 1)):
                raise ValueError(f"{name} must be in [0, 1] or NaN")
        if np.any(self._statistic < 0):
            raise ValueError("statistic must be nonnegative")
        if self._lag_seconds is not None and not np.array_equal(
            self._lag_seconds, -self._lag_seconds.T, equal_nan=True
        ):
            raise ValueError("lag_seconds must be antisymmetric")
        if np.any(
            np.isfinite(self._qvalues)
            & ~(np.isfinite(self._pvalues) & np.isfinite(self._statistic))
        ):
            raise ValueError("finite qvalues require finite pvalues and statistic")
        self._metadata = _freeze_metadata(metadata)

    def _frame(self, values: np.ndarray) -> pd.DataFrame:
        # Build an object array before Index inference: a mixed integer/float
        # tuple can otherwise round large integer account IDs through float64.
        labels = np.empty(len(self._labels), dtype=object)
        labels[:] = self._labels
        return pd.DataFrame(
            values.copy(),
            index=pd.Index(
                labels.copy(), dtype=self._axis_dtype, name=self._row_name,
                tupleize_cols=False,
            ),
            columns=pd.Index(
                labels.copy(), dtype=self._axis_dtype, name=self._column_name,
                tupleize_cols=False,
            ),
        )

    @property
    def statistic(self) -> pd.DataFrame:
        return self._frame(self._statistic)

    @property
    def pvalues(self) -> pd.DataFrame:
        return self._frame(self._pvalues)

    @property
    def qvalues(self) -> pd.DataFrame:
        return self._frame(self._qvalues)

    @property
    def support(self) -> pd.DataFrame:
        return self._frame(self._support)

    @property
    def metadata(self) -> Mapping:
        return self._metadata

    @property
    def correlation(self) -> Optional[pd.DataFrame]:
        return None if self._correlation is None else self._frame(self._correlation)

    @property
    def lag_seconds(self) -> Optional[pd.DataFrame]:
        return None if self._lag_seconds is None else self._frame(self._lag_seconds)

    @property
    def observed_support(self) -> Optional[pd.DataFrame]:
        return None if self._observed_support is None else self._frame(self._observed_support)

    def to_graph(self, *, q_threshold: float = 0.05) -> nx.Graph:
        """Keep every run label and connect pairs with finite q at most the cutoff."""
        message = "q_threshold must be finite and in (0, 1]"
        if (
            not isinstance(q_threshold, Real)
            or isinstance(q_threshold, (bool, np.bool_))
            or not 0 < q_threshold <= 1
        ):
            raise ValueError(message)
        threshold = float(q_threshold)
        if threshold == 0:
            raise ValueError(message)
        graph = nx.Graph(metadata=_mutable_metadata(self._metadata), q_threshold=threshold)
        graph.add_nodes_from(self._labels)

        for row, qvalues in enumerate(self._qvalues):
            upper = qvalues[row + 1:]
            for col in np.flatnonzero(np.isfinite(upper) & (upper <= threshold)) + row + 1:
                row_label = self._labels[row]
                col_label = self._labels[col]
                statistic = float(self._statistic[row, col])
                attributes: dict[str, Any] = {
                    "statistic": statistic,
                    "pvalue": float(self._pvalues[row, col]),
                    "qvalue": float(qvalues[col]),
                    "support": float(self._support[row, col]),
                    "weight": statistic,
                }
                if self._observed_support is not None:
                    attributes["observed_support"] = float(self._observed_support[row, col])
                if self._correlation is not None:
                    attributes["correlation"] = float(self._correlation[row, col])
                if self._lag_seconds is not None:
                    lag = float(self._lag_seconds[row, col])
                    attributes["lag_seconds"] = lag
                    if np.isfinite(lag):
                        attributes["lag_row"] = row_label
                        attributes["lag_column"] = col_label
                graph.add_edge(row_label, col_label, **attributes)
        return graph
