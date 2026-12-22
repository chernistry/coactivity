"""Online forecasts of a synthetic or non-personal joint signal.

The reset filter follows Adams and MacKay (https://arxiv.org/abs/0710.3742).
The ensemble uses a fixed-share variant with a nonuniform restart prior
(Herbster and Warmuth, https://doi.org/10.1023/A:1007424614876).
Each context starts afresh without external weights or observations from other rows.
"""

import numpy as np

from .forecast import LENGTH, _forecast
from .schema import ContractError

_HAZARD = 1 / 12
_SHARE = 0.025
_BETA = 0.5
_HALF_LIVES = (1, 4)
_LAGS = 20
_ERROR = 0.2
# History, two decay rates, reset filter, persistence, reversal, lags 1..20.
_PRIOR = (0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.15) + (0.20 / (_LAGS - 1),) * (
    _LAGS - 1
)


def _descriptor(method):
    if not isinstance(method, str) or method not in (
        "mixture",
        "changepoint",
        "history",
    ):
        raise ContractError("unknown_online_method")
    if method == "history":
        return dict(
            format="pair-presence-history-v1",
            history_length=LENGTH,
            beta_per_outcome=_BETA,
        )
    spec = dict(
        format=f"pair-presence-{method}-v1",
        history_length=LENGTH,
        hazard=_HAZARD,
        beta_per_outcome=_BETA,
    )
    if method == "mixture":
        spec.update(
            half_lives=list(_HALF_LIVES),
            decay_prior_weight=1,
            lags=list(range(1, _LAGS + 1)),
            persistence_error=_ERROR,
            restart_prior=list(_PRIOR),
            share=_SHARE,
        )
    return spec


def _changepoint_path(x):
    """Column t predicts bin t using only x[:, :t], including elapsed gaps."""
    rows, length = x.shape
    path = np.empty((rows, length + 1))
    zeros = np.zeros((rows, 1))
    mass = np.ones_like(zeros)
    hits = support = zeros
    for t in range(length + 1):
        # One beta posterior per possible run length, including a fresh run.
        q = (hits + _BETA) / (support + 2 * _BETA)
        path[:, t] = (mass * q).sum(axis=1)
        if t == length:
            break
        y = x[:, t : t + 1]
        known = np.isfinite(y)
        mass *= np.where(known, np.where(y == 1, q, 1 - q), 1)
        mass /= mass.sum(axis=1, keepdims=True)
        # A missing observation has likelihood one but a change can still occur.
        mass = np.hstack((zeros + _HAZARD, (1 - _HAZARD) * mass))
        hits = np.hstack((zeros, hits + np.where(known, y, 0)))
        support = np.hstack((zeros, support + known))
    return path


def _mixture_path(x, changepoint):
    """Score each expert on the next observed outcome after predicting it."""
    rows, length = x.shape
    path = np.empty_like(changepoint)
    prior = np.asarray(_PRIOR)
    weights = np.broadcast_to(prior, (rows, len(prior))).copy()
    hits = np.zeros((rows, 1))
    support = np.zeros_like(hits)
    decay = 0.5 ** (1 / np.asarray(_HALF_LIVES))
    recent_hits = np.zeros((rows, len(decay)))
    recent_support = np.zeros_like(recent_hits)
    lag_hits = np.zeros((rows, 2, _LAGS))
    lag_support = np.zeros_like(lag_hits)
    padded = np.pad(x, ((0, 0), (_LAGS, 0)), constant_values=np.nan)
    for t in range(length + 1):
        base = (hits + _BETA) / (support + 2 * _BETA)
        recent = (recent_hits + base) / (recent_support + 1)
        # Keep true time offsets. Missing or unavailable sources fall back to
        # the history rate *at this origin*, including for the reversal expert.
        sources = padded[:, t : t + _LAGS][:, ::-1]
        last = sources[:, :1]
        same = _ERROR + (1 - 2 * _ERROR) * last
        stay = np.where(np.isfinite(last), same, base)
        reverse = np.where(np.isfinite(last), 1 - same, base)
        rates = (lag_hits + _BETA) / (lag_support + 2 * _BETA)
        lag = np.where(sources == 1, rates[:, 1], rates[:, 0])
        lag = np.where(np.isfinite(sources), lag, base)
        experts = np.hstack(
            (base, recent, changepoint[:, t : t + 1], stay, reverse, lag)
        )
        path[:, t] = (weights * experts).sum(axis=1)
        if t == length:
            break
        y = x[:, t : t + 1]
        known = np.isfinite(y)
        value = np.where(known, y, 0)
        weights *= np.where(known, np.where(y == 1, experts, 1 - experts), 1)
        weights /= weights.sum(axis=1, keepdims=True)
        weights = (1 - _SHARE) * weights + _SHARE * prior
        hits += value
        support += known
        recent_hits = recent_hits * decay + value
        recent_support = recent_support * decay + known
        for state in (0, 1):
            match = sources == state
            lag_hits[:, state] += match * value
            lag_support[:, state] += match & known
    return path


def online_predictions(x):
    """Benchmark kernel for pre-screened (n, 64) rows of 0, 1 or NaN.

    Use forecast_online for coverage checks, abstention and a provenance record.
    The kernel returns probabilities even for unsupported synthetic contexts.
    """
    if np.ma.isMaskedArray(x):
        raise ContractError("invalid_online_history")
    try:
        a = np.asarray(x)
    except (TypeError, ValueError) as exc:
        raise ContractError("invalid_online_history") from exc
    if a.ndim != 2 or a.shape[1] != LENGTH or a.dtype.kind not in "biuf":
        raise ContractError("invalid_online_history")
    result = {name: np.empty(len(a)) for name in ("changepoint", "mixture")}
    for start in range(0, len(a), 512):
        chunk = slice(start, start + 512)
        batch = a[chunk]
        if not ((batch == 0) | (batch == 1) | np.isnan(batch)).all():
            raise ContractError("invalid_online_history")
        batch = batch.astype(float, copy=False)
        cp = _changepoint_path(batch)
        result["changepoint"][chunk] = cp[:, -1]
        result["mixture"][chunk] = _mixture_path(batch, cp)[:, -1]
    return result


def forecast_online(
    episodes,
    *,
    actors,
    as_of,
    method="mixture",
    namespace="local",
    access_tier="public",
):
    """Forecast the next joint outcome from 64 contiguous past windows.

    Choose "mixture", "changepoint" or the smoothed "history" reference.
    Gaps carry no label. None corrects for outcome-dependent missingness.
    """
    descriptor = _descriptor(method)

    def predict(x):
        if method == "history":
            return (np.nansum(x, axis=1) + _BETA) / (
                np.isfinite(x).sum(axis=1) + 2 * _BETA
            )
        return online_predictions(x)[method]

    return _forecast(
        episodes,
        actors=actors,
        as_of=as_of,
        namespace=namespace,
        access_tier=access_tier,
        descriptor=descriptor,
        predict=predict,
        operation="forecast_online",
    )
