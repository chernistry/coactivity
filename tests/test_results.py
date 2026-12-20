"""Tests for same-run evidence and graph projection."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coactivity.core.results import PairwiseResult

LABELS = [("site", "b"), ("site", "a"), ("other", "idle")]
MATRICES = (
    "statistic", "pvalues", "qvalues", "support", "correlation", "lag_seconds",
    "observed_support",
)


def _matrix(values):
    return pd.DataFrame(
        values,
        index=pd.Index(LABELS, name="row", tupleize_cols=False),
        columns=pd.Index(LABELS, name="column", tupleize_cols=False),
    )


@pytest.fixture
def inputs():
    nan = np.nan
    return {
        "statistic": _matrix([
            [0, 0.912345678901234, 0.9], [0.912345678901234, 0, 1], [0.9, 1, 0],
        ]),
        "pvalues": _matrix([[nan, 0.0187654321, 0.025], [0.0187654321, nan, nan], [0.025, nan, nan]]),
        "qvalues": _matrix([
            [nan, 0.05, np.nextafter(0.05, 1)],
            [0.05, nan, nan],
            [np.nextafter(0.05, 1), nan, nan],
        ]),
        "support": _matrix([[12, 9, 12], [9, 12, 10], [12, 10, 12]]),
        "correlation": _matrix([
            [0, -0.912345678901234, 0.9], [-0.912345678901234, 0, 1], [0.9, 1, 0],
        ]),
        "lag_seconds": _matrix([[0, -45, 0], [45, 0, -30], [0, 30, 0]]),
        "observed_support": _matrix([[12, 7, 12], [7, 10, 8], [12, 8, 12]]),
        "metadata": {"preprocessing": {"steps": ["fill"], "bins": np.array([2, 4])}},
    }


def test_graph_keeps_isolates_and_exact_q_threshold(inputs):
    result = PairwiseResult(**inputs)
    graph = result.to_graph()
    row, column, isolate = LABELS

    assert list(graph) == LABELS
    assert list(graph.edges) == [(row, column)]
    assert graph.degree[isolate] == 0
    assert graph.graph["q_threshold"] == 0.05
    assert graph[row][column] == {
        "statistic": 0.912345678901234,
        "pvalue": 0.0187654321,
        "qvalue": 0.05,
        "weight": 0.912345678901234,
        "support": 9,
        "observed_support": 7,
        "correlation": -0.912345678901234,
        "lag_seconds": -45,
        "lag_row": row,
        "lag_column": column,
    }
    assert result.to_graph(q_threshold=np.nextafter(0.05, 0)).number_of_edges() == 0
    assert result.to_graph(q_threshold=np.nextafter(0.05, 1)).number_of_edges() == 2
    assert result.to_graph(q_threshold=1).number_of_edges() == 2


def test_ambiguous_diagnostics_leave_q_discovery_intact(inputs):
    for field in ("correlation", "lag_seconds", "support", "observed_support"):
        inputs[field] = inputs[field].astype(float)
        inputs[field].iat[0, 1] = inputs[field].iat[1, 0] = np.nan
    result = PairwiseResult(**inputs)
    edge = result.to_graph()[LABELS[0]][LABELS[1]]

    assert edge["statistic"] == edge["weight"] == 0.912345678901234
    assert edge["qvalue"] == 0.05
    assert np.isnan(edge["correlation"])
    assert np.isnan(edge["lag_seconds"])
    assert np.isnan(edge["support"])
    assert np.isnan(edge["observed_support"])
    assert "lag_row" not in edge and "lag_column" not in edge


def test_lag_roles_follow_reversed_run_order(inputs):
    reversed_inputs = {field: inputs[field].iloc[::-1, ::-1] for field in MATRICES}
    result = PairwiseResult(**reversed_inputs, metadata=inputs["metadata"])
    edge = result.to_graph()[LABELS[0]][LABELS[1]]
    assert list(result.to_graph()) == LABELS[::-1]
    assert (edge["lag_row"], edge["lag_column"], edge["lag_seconds"]) == (
        LABELS[1], LABELS[0], 45,
    )


def test_tuple_ids_remain_scalar_when_input_uses_multiindex(inputs):
    for field in MATRICES:
        inputs[field].index = pd.MultiIndex.from_tuples(LABELS)
        inputs[field].columns = pd.MultiIndex.from_tuples(LABELS)
    result = PairwiseResult(**inputs)

    frame = result.qvalues
    assert not isinstance(frame.index, pd.MultiIndex)
    assert not isinstance(frame.columns, pd.MultiIndex)
    assert frame.at[LABELS[0], LABELS[1]] == 0.05
    assert list(result.to_graph()) == LABELS


def test_graph_has_no_effect_or_optional_diagnostic_filter(inputs):
    del inputs["correlation"], inputs["lag_seconds"], inputs["observed_support"]
    inputs["statistic"].iat[0, 1] = inputs["statistic"].iat[1, 0] = 0
    result = PairwiseResult(**inputs)

    assert result.correlation is result.lag_seconds is result.observed_support is None
    assert result.to_graph()[LABELS[0]][LABELS[1]] == {
        "statistic": 0.0, "weight": 0.0, "pvalue": 0.0187654321, "qvalue": 0.05, "support": 9,
    }


def test_matrix_axes_and_values_are_owned(inputs):
    result = PairwiseResult(**inputs)
    for field in MATRICES:
        original = inputs[field]
        frame = getattr(result, field)
        expected_value = frame.iat[0, 1]

        for exported in (original, frame):
            exported.iat[0, 1] = 24
            for axis in (exported.index, exported.columns):
                labels = axis.to_numpy(copy=False)
                labels.setflags(write=True)
                labels[0] = "mutated"

        fresh = getattr(result, field)
        assert fresh.iat[0, 1] == expected_value
        assert list(fresh.index) == list(fresh.columns) == LABELS
        assert fresh.index.name == "row"
        assert fresh.columns.name == "column"

    assert list(result.to_graph().edges) == [(LABELS[0], LABELS[1])]


def test_object_labels_preserve_large_integer_identity():
    labels = pd.Index([2**53 + 1, 0.5], dtype=object)
    values = pd.DataFrame([[np.nan, 0.01], [0.01, np.nan]], index=labels, columns=labels)
    result = PairwiseResult(
        statistic=values, pvalues=values, qvalues=values, support=values, metadata={}
    )
    assert list(result.qvalues.columns) == [2**53 + 1, 0.5]
    assert list(result.qvalues.index) == list(result.to_graph())
    assert result.qvalues.at[2**53 + 1, 0.5] == 0.01


def test_provenance_freezes_nested_input_and_graph_owns_its_copy(inputs):
    inputs["metadata"]["design"] = ("circular", {"sides": {"column"}})
    result = PairwiseResult(**inputs)
    graph = result.to_graph()
    inputs["metadata"]["preprocessing"]["steps"].append("after construction")
    inputs["metadata"]["preprocessing"]["bins"][0] = 100
    inputs["metadata"]["design"][1]["sides"].add("row")
    with pytest.raises(TypeError):
        result.metadata["preprocessing"]["steps"] = ()
    with pytest.raises(TypeError):
        result.metadata["preprocessing"]["steps"][0] = "mutated"
    with pytest.raises(AttributeError):
        result.metadata["design"][1]["sides"].add("row")

    graph.graph["metadata"]["preprocessing"]["steps"].append("after projection")
    graph.graph["metadata"]["preprocessing"]["bins"][0] = 500
    graph.graph["metadata"]["design"][1]["sides"].add("row")
    graph[LABELS[0]][LABELS[1]]["qvalue"] = 0.9
    graph.remove_node(LABELS[2])

    assert result.metadata["preprocessing"]["steps"] == ("fill",)
    assert result.metadata["preprocessing"]["bins"] == (2, 4)
    assert result.metadata["design"][1]["sides"] == frozenset({"column"})
    fresh = result.to_graph()
    assert list(fresh) == LABELS
    assert fresh[LABELS[0]][LABELS[1]]["qvalue"] == 0.05
    assert fresh.graph["metadata"]["preprocessing"] == {"steps": ["fill"], "bins": [2, 4]}
    assert fresh.graph["metadata"]["design"] == ("circular", {"sides": {"column"}})


@pytest.mark.parametrize("threshold", [0, -0.02, 1.01, np.nan, np.inf, True, "0.05"])
def test_invalid_q_threshold(inputs, threshold):
    with pytest.raises(ValueError, match="q_threshold"):
        PairwiseResult(**inputs).to_graph(q_threshold=threshold)


@pytest.mark.parametrize("labels,reason", [
    (["a", "a", "b"], "unique"),
    (["a", ["b"], "c"], "hashable"),
    (["a", None, "c"], "nonmissing"),
    (["a", np.nan, "c"], "nonmissing"),
])
def test_invalid_labels(inputs, labels, reason):
    inputs["statistic"].columns = pd.Index(labels, dtype=object, tupleize_cols=False)
    with pytest.raises(ValueError, match=reason):
        PairwiseResult(**inputs)


@pytest.mark.parametrize("field", MATRICES)
def test_each_matrix_requires_aligned_axes(inputs, field):
    inputs[field] = inputs[field].iloc[[1, 0, 2]]
    with pytest.raises(ValueError, match="square and aligned"):
        PairwiseResult(**inputs)


def test_rectangular_frame_rejected(inputs):
    inputs["support"] = inputs["support"].iloc[:, :2]
    with pytest.raises(ValueError, match="square and aligned"):
        PairwiseResult(**inputs)


@pytest.mark.parametrize("field", ["statistic", "pvalues", "qvalues", "lag_seconds"])
def test_matrix_mirror_validations(inputs, field):
    inputs[field].iat[0, 1] = 0
    with pytest.raises(ValueError, match="symmetric"):
        PairwiseResult(**inputs)


@pytest.mark.parametrize("field", ["pvalues", "statistic"])
def test_finite_q_requires_complete_inference(inputs, field):
    inputs[field].iat[0, 1] = inputs[field].iat[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite qvalues"):
        PairwiseResult(**inputs)


def test_empty_result_retains_provenance():
    empty = pd.DataFrame()
    result = PairwiseResult(
        statistic=empty, pvalues=empty, qvalues=empty, support=empty, metadata={"draws": 0},
    )

    assert result.qvalues.empty
    assert list(result.to_graph()) == []
    assert result.to_graph().graph["metadata"] == {"draws": 0}
