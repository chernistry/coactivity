"""Seasonal forecasts of a rare joint event from two separately recorded signals.

A joint window needs both signals, so the joint record holds few events. Each
signal alone occurs more often. Four logistic models estimate P(A) P(B | A) and
P(B) P(A | B) from the season and the last 64 windows of each signal. Places in
one declared group share information. The two orders are averaged in log odds.

Experimental and for non-personal process signals only. Fits read complete
windows before the cutoff and never need more inputs than forecast_next.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.special import expit

from .forecast import LENGTH, SUPPORT, _forecast
from .provenance import content_hash
from .schema import ContractError, Record, _label, utc_timestamp

_FORMAT = "pair-channels-v1"
_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
_YEAR = timedelta(days=365.2425)
_TICK = timedelta(microseconds=1)
_LEAST = 180  # usable windows of every place
_LIMIT = 20_000_000  # windows of all places
_FRESH = timedelta(days=366)  # the longest tested distance from fit to forecast
_PARTS = (("a", None), ("b", "a"), ("b", None), ("a", "b"))  # (target, given)
_TERMS, _INPUTS = 5, 4  # seasonal terms, then own rate, pulse, run and other pulse

# Prior precisions. The annual wave has SD 1.5 and the half-year wave a quarter
# of it. A place deviates with SD 2 in level, SD 0.3 in the annual wave and with
# ten times the slope precision in each slope.
_WAVES = np.array([1.0, 16.0, 1.0, 16.0])
_RIDGE = np.array([1.0, 0.1, 1.0, 0.1])
_SHARED = np.concatenate([[0.0], _WAVES / 1.5**2])
_PLACE = np.concatenate([[1 / 2.0**2], _WAVES / 0.3**2])
_SLOPE = 10.0


def _contexts(x):
    """The 64 values before each window. Windows without 64 earlier ones stay unknown."""
    out = np.full((len(x), LENGTH), np.nan)
    if len(x) > LENGTH:
        out[LENGTH:] = np.lib.stride_tricks.sliding_window_view(x[:-1], LENGTH)
    return out


def _supported(w):
    """The package rule: 32 resolved windows, one of them among the last eight."""
    seen = np.isfinite(w)
    return (seen.sum(1) >= SUPPORT) & seen[:, -8:].any(1)


def _signals(w):
    """Smoothed log odds, a pulse halved per window since the last event, and the run."""
    back = (w == 1)[:, ::-1]
    k, n = back.sum(1), np.isfinite(w).sum(1)
    pulse = np.where(back.any(1), 0.5 ** np.argmax(back, 1), 0.0)
    run = np.where(back.all(1), LENGTH, np.argmin(back, 1))
    return np.column_stack([np.log(k + 0.5) - np.log(n - k + 0.5), pulse, np.log1p(run)])


def _joint(a, b):
    """One recorded absence settles a window even if the other signal is unknown."""
    return np.where((a == 0) | (b == 0), 0.0, np.where((a == 1) & (b == 1), 1.0, np.nan))


def _season(t):
    """Intercept, then annual and half-year waves. Time runs in years from 2000."""
    angle = 2 * np.pi * np.asarray(t, float)[:, None] * np.arange(1, 3)
    return np.column_stack([np.ones(len(angle)), np.cos(angle), np.sin(angle)])


def _newton(x, y, edges, shared, place):
    """Penalized logistic fit with a deviation of every coefficient in every place.

    One Jeffreys pseudo-outcome anchors the shared intercept. Deviations are
    eliminated place by place, so the cost grows linearly with their number.
    """
    m, spans = x.shape[1], list(zip(edges[:-1], edges[1:]))
    group = np.repeat(np.arange(len(spans)), np.diff(edges))
    w, d = np.zeros(m), np.zeros((len(spans), m))
    w[0] = np.log(y.sum() + 0.5) - np.log(len(y) - y.sum() + 0.5)

    def objective(w, d):
        f = (x * (w + d[group])).sum(1)
        value = (np.logaddexp(0, f) - y * f).sum() + np.logaddexp(0, w[0]) - w[0] / 2
        return value + (shared * w**2).sum() / 2 + (place * d**2).sum() / 2, f

    value, f = objective(w, d)
    for _ in range(100):
        p, z = expit(f), expit(w[0])
        r, c = p - y, p * (1 - p)
        gs = np.array([x[i:j].T @ r[i:j] for i, j in spans])
        hs = np.array([(x[i:j] * c[i:j, None]).T @ x[i:j] for i, j in spans])
        g = gs.sum(0) + shared * w
        h = hs.sum(0) + np.diag(shared)
        g[0] += z - 0.5
        h[0, 0] += z * (1 - z)
        gd = gs + place * d
        solved = np.linalg.solve(hs + np.diag(place), np.concatenate([hs, gd[:, :, None]], 2))
        h -= np.einsum("sij,sjk->ik", hs, solved[:, :, :m])
        sw = np.linalg.solve(h, g - np.einsum("sij,sj->i", hs, solved[:, :, m]))
        sd = solved[:, :, m] - solved[:, :, :m] @ sw
        gain = g @ sw + (gd * sd).sum()
        if gain < 1e-9:
            return w, d
        t = 1.0
        while True:
            trial, ahead = objective(w - t * sw, d - t * sd)
            if trial <= value - 1e-4 * t * gain or t < 1e-9:
                break
            t /= 2
        w, d, value, f = w - t * sw, d - t * sd, trial, ahead
    raise ContractError("channel_fit_failed")


def _fit(times, inputs, outcomes, ridge, slope=_SLOPE):
    """Return (seasonal terms, input means, slopes) for every place.

    Places without a row take the shared coefficients and the typical means. A
    shared slope that would turn negative is removed, and no place uses one.
    """
    full = [k for k, y in enumerate(outcomes) if len(y)]
    width = len(ridge)
    if not full:
        return [(np.zeros(_TERMS), np.zeros(width), np.zeros(width)) for _ in outcomes]
    edges = np.concatenate([[0], np.cumsum([len(outcomes[k]) for k in full])])
    y = np.concatenate([outcomes[k] for k in full])
    base = _season(np.concatenate([times[k] for k in full]))
    centers = np.array([inputs[k].mean(0) for k in full])
    z = np.concatenate([inputs[k] - m for k, m in zip(full, centers)])
    keep = np.arange(width)
    while True:
        x = np.column_stack([base, z[:, keep]])
        w, d = _newton(
            x, y, edges, np.append(_SHARED, ridge[keep]), np.append(_PLACE, slope * ridge[keep])
        )
        if (w[_TERMS:] >= 0).all():
            break
        keep = keep[w[_TERMS:] >= 0]
    rank = {k: i for i, k in enumerate(full)}
    out = []
    for k in range(len(outcomes)):
        i = rank.get(k)
        total = w if i is None else w + d[i]
        slopes = np.zeros(width)
        slopes[keep] = np.maximum(total[_TERMS:], 0)
        out.append((total[:_TERMS], centers.mean(0) if i is None else centers[i], slopes))
    return out


def _probabilities(parts, t, a, b):
    """Joint probability from the signals of both channels before each window."""
    signals, season, logits = {"a": a, "b": b}, _season(t), []
    for (target, _), v in zip(_PARTS, np.asarray(parts)):
        other = signals["b" if target == "a" else "a"]
        u = np.column_stack([signals[target], other[:, 1]])
        level, center, slopes = np.split(v, [_TERMS, _TERMS + _INPUTS])
        logits.append(season @ level + (u - center) @ slopes)
    # The logit of p q from the logits of p and q, exact for tiny products.
    first, second = (
        -np.logaddexp(np.logaddexp(-x, -y), -x - y) for x, y in (logits[:2], logits[2:])
    )
    return expit((first + second) / 2)


@dataclass(frozen=True)
class ChannelPlace(Record):
    """Fitted numbers of one place: 5 seasonal terms, 4 input means, 4 slopes per model."""

    name: str
    windows: int
    joint: int
    parts: tuple[tuple[float, ...], ...]
    factor_rows: tuple[int, ...]

    def __post_init__(self):
        _label(self.name, "channel_place")
        if (
            type(self.windows) is not int
            or type(self.joint) is not int
            or self.windows < _LEAST
            or not 0 <= self.joint <= self.windows
        ):
            raise ContractError("invalid_channel_counts")
        counts = self.factor_rows
        if (
            not isinstance(counts, (list, tuple))
            or len(counts) != len(_PARTS)
            or not all(type(n) is int and self.joint <= n <= _LIMIT for n in counts)
            or not counts[0] or not counts[2]
            or max(counts[1], counts[3]) > min(counts[0], counts[2], self.windows)
        ):
            raise ContractError("invalid_channel_support")
        object.__setattr__(self, "factor_rows", tuple(counts))
        size = _TERMS + 2 * _INPUTS
        if not isinstance(self.parts, (tuple, list)) or len(self.parts) != len(_PARTS):
            raise ContractError("invalid_channel_parameters")
        for part in self.parts:
            if (
                not isinstance(part, (tuple, list))
                or len(part) != size
                or not all(type(v) in (int, float) and abs(v) <= 1e3 for v in part)
                or min(part[-_INPUTS:]) < 0
            ):
                raise ContractError("invalid_channel_parameters")
        object.__setattr__(self, "parts", tuple(tuple(float(v) for v in p) for p in self.parts))


@dataclass(frozen=True)
class ChannelModel(Record):
    """Data-only model of one declared group. Save to_dict() as JSON to reuse it."""

    format: str
    as_of: datetime
    window_us: int
    history_sha256: str
    places: tuple[ChannelPlace, ...]

    def __post_init__(self):
        if self.format != _FORMAT:
            raise ContractError("unknown_channel_model")
        if not isinstance(self.as_of, (str, datetime)):
            raise ContractError("invalid_channel_cutoff")
        object.__setattr__(self, "as_of", utc_timestamp(self.as_of))
        if type(self.window_us) is not int or not 1 <= self.window_us <= timedelta.max // _TICK:
            raise ContractError("invalid_channel_window")
        digest = self.history_sha256
        if type(digest) is not str or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            raise ContractError("invalid_channel_history_digest")
        if not isinstance(self.places, (tuple, list)) or not self.places:
            raise ContractError("invalid_channel_places")
        places = []
        for place in self.places:
            if isinstance(place, Mapping):
                try:
                    place = ChannelPlace(**place)
                except TypeError:
                    raise ContractError("invalid_channel_places") from None
            if type(place) is not ChannelPlace:
                raise ContractError("invalid_channel_places")
            places.append(place)
        if len({p.name for p in places}) != len(places):
            raise ContractError("duplicate_channel_place")
        object.__setattr__(self, "places", tuple(places))


def _values(raw):
    if isinstance(raw, (tuple, list)):
        raw = [np.nan if v is None else v for v in raw]
    elif not isinstance(raw, np.ndarray) or np.ma.isMaskedArray(raw):
        raise ContractError("invalid_channel_values")
    try:
        x = np.asarray(raw)
    except ValueError:
        raise ContractError("invalid_channel_values") from None
    if x.ndim != 1 or x.dtype.kind not in "biuf":
        raise ContractError("invalid_channel_values")
    x = x.astype(float)
    if not (np.isnan(x) | (x == 0) | (x == 1)).all():
        raise ContractError("invalid_channel_values")
    return x


def _read(histories, cutoff, window):
    """Validate every record and keep its first window, both signals and their digest."""
    if not isinstance(histories, Mapping) or not histories:
        raise ContractError("expected_channel_histories")
    places, digest, total = {}, [], 0
    for name, row in histories.items():
        _label(name, "channel_place")
        if not isinstance(row, Mapping) or set(row) != {"start", "a", "b"}:
            raise ContractError("invalid_channel_history")
        start, a, b = utc_timestamp(row["start"]), _values(row["a"]), _values(row["b"])
        if len(a) != len(b):
            raise ContractError("unaligned_channel_history")
        total += len(a)
        if total > _LIMIT:
            raise ContractError("channel_history_limit")
        try:
            end = start + len(a) * window
            late = end > cutoff
        except OverflowError:
            late = True
        if late:
            raise ContractError("future_channel_history")
        if end != cutoff:
            raise ContractError("channel_history_cutoff")
        text = ["".join("?" if v != v else str(int(v)) for v in x) for x in (a, b)]
        digest.append([name, start, *text])
        places[name] = start, a, b
    return dict(sorted(places.items())), content_hash([window // _TICK, sorted(digest)])


def fit_channels(histories, *, as_of, window=timedelta(days=1)):
    """Fit one declared group of comparable places on windows complete by as_of.

    histories maps each place to its first window start and two aligned lists,
    {"start": ..., "a": [...], "b": [...]}, over consecutive windows of one
    width ending exactly at as_of. Use 1 for an occurrence, 0 for its absence and None for unknown. The
    first 64 windows only provide context. Every place needs 180 further windows
    with a resolved joint outcome and enough context. Group places that share
    a climate or a process. A place without siblings can form its own group.
    """
    return _fit_channels(histories, as_of, window, _SLOPE)


def _fit_channels(histories, as_of, window, slope):
    cutoff = utc_timestamp(as_of)
    if not isinstance(window, timedelta) or window < _TICK:
        raise ContractError("invalid_channel_window")
    places, digest = _read(histories, cutoff, window)
    prepared = []
    for start, a, b in places.values():
        y = _joint(a, b)
        prepared.append(
            dict(
                a=a,
                b=b,
                y=y,
                ok=_supported(_contexts(y)),
                t=(start - _EPOCH) / _YEAR + np.arange(len(a)) * (window / _YEAR),
                signals=dict(a=_signals(_contexts(a)), b=_signals(_contexts(b))),
            )
        )
    used = [s["ok"] & np.isfinite(s["y"]) for s in prepared]
    if min(int(u.sum()) for u in used) < _LEAST:
        raise ContractError("insufficient_channel_history")
    fits, support = [], []
    for target, given in _PARTS:
        rows = [
            np.flatnonzero(s["ok"] & np.isfinite(s[target]) & (True if given is None else s[given] == 1))
            for s in prepared
        ]
        other = "b" if target == "a" else "a"
        inputs = [
            np.column_stack([s["signals"][target], s["signals"][other][:, 1]])[k]
            for s, k in zip(prepared, rows)
        ]
        times, outcomes = ([s[c][k] for s, k in zip(prepared, rows)] for c in ("t", target))
        if given is None and any(not len(k) for k in rows):
            raise ContractError("unobserved_channel")
        support.append([len(k) for k in rows])
        fits.append(_fit(times, inputs, outcomes, _RIDGE, slope))
    return ChannelModel(
        _FORMAT,
        cutoff,
        window // _TICK,
        digest,
        tuple(
            ChannelPlace(
                name,
                int(u.sum()),
                int(s["y"][u].sum()),
                # Store six decimals. Last-bit differences can still affect rounding.
                tuple(tuple(round(float(v), 6) + 0.0 for v in np.concatenate(f[k])) for f in fits),
                tuple(counts[k] for counts in support),
            )
            for k, (name, s, u) in enumerate(zip(places, prepared, used))
        ),
    )


def forecast_channels(
    episodes, *, actors, as_of, model, place=None, namespace="local", access_tier="public"
):
    """Forecast both signals in the next window with a model fitted by fit_channels.

    Supply the same 64 adjacent windows as for forecast_next, of the fitted
    width. The model may be at most 366 days old. The shared rules for missing
    history decide on abstention before the model is used.
    """
    if type(model) is not ChannelModel:
        raise ContractError("expected_channel_model")
    cutoff = utc_timestamp(as_of)
    if model.as_of > cutoff:
        raise ContractError("future_channel_model")
    if cutoff - model.as_of > _FRESH:
        raise ContractError("stale_channel_model")
    named = {p.name: p for p in model.places}
    if place is None and len(named) == 1:
        place = model.places[0].name
    if not isinstance(place, str) or place not in named:
        raise ContractError("unknown_channel_place")

    def predict(a, b):
        t = np.array([(cutoff - _EPOCH) / _YEAR])
        return _probabilities(named[place].parts, t, _signals(a), _signals(b))

    return _forecast(
        episodes,
        actors=actors,
        as_of=as_of,
        namespace=namespace,
        access_tier=access_tier,
        descriptor=dict(format=_FORMAT, model_sha256=content_hash(model), place=place),
        predict=predict,
        operation="forecast_channels",
        width=timedelta(microseconds=model.window_us),
        signals=True,
    )
