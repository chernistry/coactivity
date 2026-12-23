"""Experimental one-window joint-event forecasts for two process signals.

Only the past 64 aligned windows enter the estimator. Input window completeness
is interpreted by coactivity.coverage. No timestamps or identifiers enter the
learned features. The prototype is trained on synthetic series and evaluated retrospectively.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.special import expit

from .coverage import coverage_run
from .provenance import ProvenanceRecord, content_hash, make_record
from .schema import ContractError, Record, utc_timestamp

LENGTH = 64
SUPPORT = 32
LAGS = (2, 3, 4, 6, 8, 12, 16, 24)
VERSION = "pair-presence-v1"
LINEAR = "pair-presence-linear-v1"


def _features(x):
    """Return bounded rates, evidence counts, recency and cycle contrasts."""
    seen = np.isfinite(x)
    value = np.where(seen, x, 0)
    n = seen.sum(1)
    prior = (value.sum(1) + 0.5) / (n + 1)
    history = [prior, n / LENGTH]
    for width in (1, 2, 4, 8, 16, 32):
        count = seen[:, -width:].sum(1)
        rate = (value[:, -width:].sum(1) + prior) / (count + 1)
        history.extend([rate, count / width])
    for lag in LAGS:
        matches = seen[:, :-lag] & seen[:, lag:]
        diff = (value[:, :-lag] - prior[:, None]) * (value[:, lag:] - prior[:, None])
        cov = (matches * diff).sum(1) / np.maximum(matches.sum(1), 1)
        count = seen[:, -lag::-lag].sum(1)
        rate = (value[:, -lag::-lag].sum(1) + prior) / (count + 1)
        history.extend([rate, count / (LENGTH // lag), cov, cov * (rate - prior)])
    return np.column_stack(history)


def _numbers(x, shape):
    if not shape:
        return type(x) in (int, float)
    return (
        type(x) is list
        and len(x) == shape[0]
        and all(_numbers(v, shape[1:]) for v in x)
    )


def _unpack(model):
    if not isinstance(model, dict) or model.get("format") not in (VERSION, LINEAR):
        raise ContractError("unknown_forecast_model")
    p = 14 + 4 * len(LAGS)
    spec = dict(mean=(p,), scale=(p,))
    if model["format"] == LINEAR:
        spec.update(weight=(p,), bias=())
    else:
        spec.update(hidden=(p, 24), bias=(24,), output=(24,), intercept=())
    if set(model) != set(spec) | {"format"} or any(
        not _numbers(model[k], shape) for k, shape in spec.items()
    ):
        raise ContractError("invalid_forecast_parameters")
    try:
        arrays = [np.asarray(model[k], dtype=float) for k in spec]
    except (OverflowError, ValueError) as exc:
        raise ContractError("invalid_forecast_parameters") from exc
    if (
        any(not np.isfinite(a).all() or (abs(a) > 1000).any() for a in arrays)
        or (arrays[1] < 1e-6).any()
    ):
        raise ContractError("invalid_forecast_parameters")
    return arrays


def _probabilities(model, x):
    mean, scale, *rest = _unpack(model)
    features = (_features(x) - mean) / scale
    if model["format"] == LINEAR:
        weight, bias = rest
        return expit(features @ weight + bias)
    hidden, bias, output, intercept = rest
    return expit(np.tanh(features @ hidden + bias) @ output + intercept)


@dataclass(frozen=True)
class PairForecast(Record):
    start: datetime
    stop: datetime
    observed: int
    positives: int
    unknown: int
    probability: Optional[float]
    reference_rate: Optional[float]
    reason: Optional[str]
    model_sha256: str
    snapshot: ProvenanceRecord
    scope: str


def forecast_next(
    episodes, *, actors, as_of, model, namespace="local", access_tier="public"
):
    """Forecast both signals occurring in the next equal-duration window.

    Supply exactly 64 adjacent UTC windows ending at as_of, including empty
    windows. A missing channel history must be encoded as incomplete coverage.
    The caller must use a snapshot available by the cutoff, excluding revisions
    received later. The order of the two signals within a window does not matter.
    """
    _unpack(model)
    return _forecast(
        episodes,
        actors=actors,
        as_of=as_of,
        namespace=namespace,
        access_tier=access_tier,
        descriptor=model,
        predict=lambda x: _probabilities(model, x),
    )


def _forecast(
    episodes,
    *,
    actors,
    as_of,
    namespace,
    access_tier,
    descriptor,
    predict,
    operation="forecast_next",
    width=None,
    signals=False,
):
    """Apply the same history, abstention and provenance rules to each estimator.

    With signals, predict receives both recorded signals instead of their joint
    presence. A fitted estimator may also fix the window width it accepts.
    """
    cutoff = utc_timestamp(as_of)
    run = coverage_run(
        episodes, actors=actors, namespace=namespace, access_tier=access_tier
    )
    ordered = sorted(run.episodes, key=lambda e: e.window)
    if len(ordered) != LENGTH:
        raise ContractError("expected_64_history_windows")
    span = ordered[0].window[1] - ordered[0].window[0]
    if width is not None and span != width:
        raise ContractError("forecast_window_mismatch")
    width = span
    last = ordered[0].window[0]
    values = []
    for episode in ordered:
        start, stop = episode.window
        if start != last or stop - start != width or stop > cutoff:
            raise ContractError("unaligned_or_future_window")
        last = stop
        values.append(
            {"confirmed": 1, "excluded": 0, "possible": np.nan}[episode.presence]
        )
    if last != cutoff:
        raise ContractError("history_cutoff_mismatch")
    try:
        end = cutoff + width
    except OverflowError as exc:
        raise ContractError("forecast_out_of_range") from exc
    x = np.array(values, dtype=float)
    n = int(np.isfinite(x).sum())
    k = int(np.nansum(x))
    reason = None
    if n < SUPPORT:
        reason = "insufficient_observation"
    elif not np.isfinite(x[-8:]).any():
        reason = "stale_history"
    inputs = [x[None, :]]
    if signals:
        state = {"seen": 1.0, "absent": 0.0, "unknown": np.nan}
        inputs = [np.array([[state[c.status] for c in side]]) for side in zip(*((e.a, e.b) for e in ordered))]
    p = None if reason else float(predict(*inputs)[0])
    rate = None if reason else (k + 0.5) / (n + 1)
    if p is not None and not 0 <= p <= 1:
        raise ContractError("invalid_forecast_probability")
    digest = content_hash(descriptor)
    result = dict(
        start=cutoff,
        stop=end,
        observed=n,
        positives=k,
        unknown=LENGTH - n,
        probability=p,
        reference_rate=rate,
        reason=reason,
        model_sha256=digest,
        scope="experimental_nonpersonal_process_signals_only",
    )
    receipt = make_record(
        operation,
        dict(format=descriptor["format"], model=digest, as_of=cutoff),
        [run.snapshot.output_hash],
        result,
        parents=(run.snapshot.provenance_id,),
        access_tier=run.access_tier,
    )
    return PairForecast(snapshot=receipt, **result)


def read_model(path):
    """Read data-only numeric coefficients from a local file."""
    with Path(path).open("rb") as stream:
        data = stream.read(131073)
    if len(data) > 131072:
        raise ContractError("forecast_model_too_large")

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ContractError("duplicate_forecast_parameter")
        return obj

    try:
        model = json.loads(data, object_pairs_hook=unique)
    except (ValueError, RecursionError) as exc:
        raise ContractError("invalid_forecast_json") from exc
    _unpack(model)
    return model
