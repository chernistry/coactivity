"""Opt-in probability estimates for low-incidence process pairs.

The shipped asset is numeric. Training, calibration and validation use
independent synthetic streams. The general-purpose default is unchanged.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional
import hashlib
import json
from importlib.resources import files

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from .forecast import _forecast
from .schema import ContractError, Record, utc_timestamp

_DIGEST = "e4270a60ac0c89d1a55d8cdc2eb7b08185ea66b82a66431e90ff4855ee716541"
_FORMAT = "pair-presence-rare-v1"


def _features(x):
    """Summarize a screened binary prefix. Never collapse elapsed gaps."""
    known = np.isfinite(x)
    one = x == 1
    n = known.sum(1)
    k = one.sum(1)
    age = np.arange(63, -1, -1)
    columns = [
        np.log1p(k),
        n / 64,
        np.log((k + 0.5) / (n + 1)),
        np.log1p(np.where(one, age, 64).min(1)),
        np.where(known, age, 64).min(1),
        one[:, -1],
        ((~known[:, 1:]) & known[:, :-1]).sum(1),
    ]
    for width in (2, 7, 16, 32):
        columns.extend((np.log1p(one[:, -width:].sum(1)), known[:, -width:].mean(1)))
    for lag in (1, 2, 4, 7, 10, 12, 14, 20, 24):
        recurrent = (one[:, lag:] & one[:, :-lag]).sum(1)
        columns.extend((np.log1p(recurrent), one[:, -lag]))
    return np.column_stack(columns)


def _read():
    raw = files("coactivity").joinpath("rare_network.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ContractError("rare_asset_mismatch")
    return json.loads(raw)


def _logits(model, features):
    z = ((features - model["mean"]) / model["scale"]).clip(-8, 8)
    hidden = np.tanh(z @ model["hidden"] + model["bias"])
    return hidden @ model["weight"] + model["intercept"]


def _predict(x, *, calibrated=True):
    model = _read()
    raw = _logits(model, _features(x))
    if calibrated:
        raw = model["offset"] + model["slope"] * raw
    return expit(raw)


def _array(values, *, binary=False):
    try:
        a = np.asarray(values)
    except (ValueError, TypeError):
        raise ContractError("invalid_calibration_vector") from None
    if (
        np.ma.isMaskedArray(values)
        or a.ndim != 1
        or not a.size
        or a.dtype.kind not in ("biuf" if binary else "iuf")
    ):
        raise ContractError("invalid_calibration_vector")
    if binary:
        if not np.isin(a, [0, 1]).all():
            raise ContractError("unresolved_calibration_outcome")
    elif not ((0 < a) & (a < 1)).all():
        raise ContractError("invalid_calibration_probability")
    a = a.astype(float)
    if not binary and not ((0 < a) & (a < 1)).all():
        raise ContractError("invalid_calibration_probability")
    return a


@dataclass(frozen=True)
class RareCalibration(Record):
    """Data-only adjustment of the frozen network's published probabilities."""

    model_sha256: str
    as_of: datetime
    rows: int
    positive: int
    prior_rate: Optional[float]
    offset: float
    slope: float

    def __post_init__(self):
        if type(self.model_sha256) is not str or self.model_sha256 != _DIGEST:
            raise ContractError("rare_calibration_model_mismatch")
        if (
            type(self.rows) is not int
            or type(self.positive) is not int
            or self.rows < 32
            or not 0 <= self.positive <= self.rows
        ):
            raise ContractError("invalid_calibration_counts")
        if self.prior_rate is not None and not (
            type(self.prior_rate) is float and 0 < self.prior_rate < 1
        ):
            raise ContractError("invalid_calibration_prior")
        if not (
            type(self.offset) is float
            and type(self.slope) is float
            and abs(self.offset) <= 1e5
            and 0 <= self.slope <= 1e3
        ):
            raise ContractError("invalid_calibration_parameters")
        if not isinstance(self.as_of, (str, datetime)):
            raise ContractError("invalid_calibration_cutoff")
        object.__setattr__(self, "as_of", utc_timestamp(self.as_of))

    def calibrate(self, probabilities):
        """Map an array of base rare forecasts, preserving their order."""
        return expit(self.offset + self.slope * logit(_array(probabilities)))


def _prior(prior_rate):
    if prior_rate is None:
        strength, rate = 1.0, 0.5
    else:
        if (
            isinstance(prior_rate, (bool, np.bool_))
            or not isinstance(prior_rate, (int, float, np.integer, np.floating))
            or not 0 < prior_rate < 1
            or not 0 < float(prior_rate) < 1
        ):
            raise ContractError("invalid_calibration_prior")
        prior_rate = float(prior_rate)
        strength, rate = 30.0, prior_rate
    return strength, rate, prior_rate


def _smoothed_logit(y, strength, rate):
    # Computing p first can round it to 1 or 0 when one class is absent.
    positives = int(y.sum())
    hits = positives + strength * rate
    misses = (len(y) - positives) + strength * (1 - rate)
    return np.log(hits) - np.log(misses)


def fit_rare_rate(outcomes, *, as_of, prior_rate=None):
    """Fit a constant smoothed reference for one prespecified season or group."""
    y = _array(outcomes, binary=True)
    strength, rate, prior_rate = _prior(prior_rate)
    offset = _smoothed_logit(y, strength, rate)
    return RareCalibration(
        _DIGEST, as_of, len(y), int(y.sum()), prior_rate, float(offset), 0.0
    )


def fit_rare_calibration(probabilities, outcomes, *, as_of, prior_rate=None):
    """Fit a monotone map on earlier, resolved and out-of-sample predictions.

    Pass unadjusted forecast_rare probabilities and corresponding binary labels
    that were available by as_of. The caller must enforce chronological order
    and group membership. A supplied historical rate contributes 30 pseudo-days
    at the average logit. Otherwise apply one Jeffreys pseudo-observation.
    """
    x = logit(_array(probabilities))
    y = _array(outcomes, binary=True)
    if x.shape != y.shape or len(y) < 32:
        raise ContractError("expected_32_aligned_calibration_rows")
    strength, rate, prior_rate = _prior(prior_rate)
    center = x.mean()
    z = x - center
    start = _smoothed_logit(y, strength, rate)

    def objective(w):
        a, b = w
        f = a + b * z
        residual = expit(f) - y
        value = (
            (np.logaddexp(0, f) - y * f).sum()
            + strength * (np.logaddexp(0, a) - rate * a)
            + 2.5 * b * b
        )
        grad = np.array(
            [residual.sum() + strength * (expit(a) - rate), z @ residual + 5 * b]
        )
        return value, grad

    result = minimize(
        objective,
        [start, 0.0],
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (0, None)],
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise ContractError("calibration_fit_failed")
    a, b = result.x
    return RareCalibration(
        _DIGEST,
        as_of,
        len(y),
        int(y.sum()),
        prior_rate,
        float(a - b * center),
        float(b),
    )


def forecast_rare(
    episodes,
    *,
    actors,
    as_of,
    calibration=None,
    namespace="local",
    access_tier="public",
):
    """Forecast a prespecified low-incidence joint outcome in the next window.

    Use only when rarity is plausible before observing the supplied history.
    A short run of zeros cannot establish a rare base rate. Calibration comes
    from a synthetic population and need not transfer to a particular process.
    """
    descriptor = dict(format=_FORMAT, weights_sha256=_DIGEST)
    if calibration is not None:
        if type(calibration) is not RareCalibration:
            raise ContractError("expected_rare_calibration")
        if calibration.as_of > utc_timestamp(as_of):
            raise ContractError("future_rare_calibration")
        descriptor["calibration"] = calibration.to_dict()

    def predict(x):
        if calibration is not None and calibration.slope == 0:
            return np.full(len(x), expit(calibration.offset))
        p = _predict(x)
        return p if calibration is None else calibration.calibrate(p)

    return _forecast(
        episodes,
        actors=actors,
        as_of=as_of,
        namespace=namespace,
        access_tier=access_tier,
        descriptor=descriptor,
        predict=predict,
        operation="forecast_rare",
    )
