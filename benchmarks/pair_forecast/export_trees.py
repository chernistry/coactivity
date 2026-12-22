"""Recreate and cross-check the fixed numeric asset with the pinned research stack."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn

from comparison import CASES, design, sample, select, train_trees
from coactivity.boost import _evaluate


def export(model):
    if sklearn.__version__ != "1.10.0" or model.n_features_in_ != 48:
        raise RuntimeError("Expected the pinned numeric 48-feature estimator")
    # Only the offline exporter depends on this version's private tree layout.
    trees = []
    for (tree,) in model._predictors:
        rows = []
        for node in tree.nodes:
            if node["is_categorical"]:
                raise ValueError("Only numeric splits are supported")
            if node["is_leaf"]:
                rows.append(float(node["value"]))
            else:
                rows.append(
                    [
                        int(node["feature_idx"]),
                        float(node["num_threshold"]),
                        int(node["left"]),
                        int(node["right"]),
                    ]
                )
        trees.append(rows)
    return dict(bias=float(model._baseline_prediction.item()), trees=trees)


def serialize(model):
    rows = ",\n".join(
        json.dumps(t, separators=(",", ":"), allow_nan=False) for t in model["trees"]
    )
    return (
        '{"bias":'
        + json.dumps(model["bias"], allow_nan=False)
        + ',"trees":[\n'
        + rows
        + "\n]}\n"
    ).encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fitted, losses, _ = train_trees()
    choice, model = fitted["stacked"]
    if select(losses) != choice or choice != "stacked-96":
        raise RuntimeError("Unexpected validation winner")
    raw = serialize(export(model))
    parsed = json.loads(raw)
    for case in CASES:
        x = sample("test", case)[0]
        z = design(x)
        pred = _evaluate(parsed, z)
        np.testing.assert_allclose(
            pred, model.predict_proba(z)[:, 1], rtol=0, atol=1e-12
        )
        print(case, len(pred), "parity", flush=True)
    print(hashlib.sha256(raw).hexdigest(), flush=True)
    args.out.write_bytes(raw)
