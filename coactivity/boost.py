"""Opt-in joint forecast from a fixed, synthetic-only tree ensemble.

The installed model contains numeric thresholds and leaf contributions. No
training framework, external weights, downloads or object deserialization.
"""

import hashlib
import json
from importlib.resources import files

import numpy as np
from scipy.special import expit

from .forecast import _features, _forecast
from .online import _descriptor, online_predictions
from .schema import ContractError

_DIGEST = "673a5755959ddfe7f0453f40c6aa969620b49a3b158118302d77e9e7b43c8f3d"
_FORMAT = "pair-presence-boosted-v1"


def _read():
    raw = files("coactivity").joinpath("synthetic_trees.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ContractError("forecast_asset_mismatch")
    return json.loads(raw)


def _evaluate(model, z):
    """Traverse the numeric trees, preserving scikit-learn's <= tie rule."""
    output = np.full(len(z), model["bias"], dtype=float)
    for nodes in model["trees"]:
        pending = [(0, np.arange(len(z)))]
        while pending:
            i, rows = pending.pop()
            node = nodes[i]
            if isinstance(node, list):
                feature, threshold, left, right = node
                match = z[rows, feature] <= threshold
                if match.any():
                    pending.append((left, rows[match]))
                if not match.all():
                    pending.append((right, rows[~match]))
            else:
                output[rows] += node
    return expit(output)


def _predict(x):
    model = _read()
    online = online_predictions(x)
    features = np.column_stack([_features(x), online["mixture"], online["changepoint"]])
    return _evaluate(model, features)


def forecast_boosted(
    episodes, *, actors, as_of, namespace="local", access_tier="public"
):
    """Forecast both process signals occurring in the next window.

    Uses 64 contiguous completed windows, with the same abstention rules as
    forecast_online. Synthetic training does not ensure real-world calibration.
    """
    return _forecast(
        episodes,
        actors=actors,
        as_of=as_of,
        namespace=namespace,
        access_tier=access_tier,
        descriptor=dict(
            format=_FORMAT, weights_sha256=_DIGEST, online=_descriptor("mixture")
        ),
        predict=_predict,
        operation="forecast_boosted",
    )
