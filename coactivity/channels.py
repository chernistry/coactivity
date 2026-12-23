"""Seasonal forecasts of a rare joint event from two separately recorded signals.

One logistic model predicts the joint outcome from seasonal terms and the
last 64 windows of the joint record and both signals. Places in one declared
group share information, with regularized deviations for each place.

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

_FORMAT = "pair-all-signals-v1"
_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
_YEAR = timedelta(days=365.2425)
_TICK = timedelta(microseconds=1)
_LEAST = 180  # usable windows of every place
_LIMIT = 20_000_000  # windows of all places
_FRESH = timedelta(days=366)  # the longest tested distance from fit to forecast
_TERMS, _INPUTS = 5, 9  # seasonal terms, then rate, pulse and run for joint, A and B

# Prior precisions. The annual wave has SD 1.5 and the half-year wave a quarter
# of it. A place deviates with SD 2 in level, SD 0.3 in the annual wave and with
# ten times the slope precision in each slope.
_WAVES = np.array([1.0, 16.0, 1.0, 16.0])
_RIDGE = np.tile([1.0, 0.1, 1.0], 3)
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


def _inputs(a, b):
    return np.column_stack([_signals(x) for x in (_joint(a, b), a, b)])


def _probability(place, t, inputs):
    return expit(_season(t) @ place.season + (inputs - place.center) @ place.slopes)


@dataclass(frozen=True)
class ChannelPlace(Record):
    """A direct joint fit and observation counts on its training rows."""

    name: str
    windows: int
    joint: int
    observed_a: int
    observed_b: int
    season: tuple[float, ...]
    center: tuple[float, ...]
    slopes: tuple[float, ...]

    def __post_init__(self):
        _label(self.name, "channel_place")
        if (
            type(self.windows) is not int
            or type(self.joint) is not int
            or self.windows < _LEAST
            or not 0 <= self.joint <= self.windows
        ):
            raise ContractError("invalid_channel_counts")
        counts = self.observed_a, self.observed_b
        if (
            self.windows > _LIMIT
            or not all(type(n) is int and max(1, self.joint) <= n <= self.windows for n in counts)
            or sum(counts) < self.windows + self.joint
        ):
            raise ContractError("invalid_channel_support")
        for key, size in (("season", _TERMS), ("center", _INPUTS), ("slopes", _INPUTS)):
            vector = getattr(self, key)
            if (
                not isinstance(vector, (list, tuple))
                or len(vector) != size
                or not all(type(v) in (int, float) and abs(v) <= 1e3 for v in vector)
                or (key == "slopes" and min(vector) < 0)
            ):
                raise ContractError("invalid_channel_parameters")
            object.__setattr__(self, key, tuple(float(v) for v in vector))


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
        # Every fitted place also had its own 64 context windows.
        if sum(p.windows + LENGTH for p in places) > _LIMIT:
            raise ContractError("channel_history_limit")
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
    cutoff = utc_timestamp(as_of)
    if not isinstance(window, timedelta) or window < _TICK:
        raise ContractError("invalid_channel_window")
    # Timedelta subclasses can encode a finer grid than the stored microseconds.
    width = timedelta(days=window.days, seconds=window.seconds, microseconds=window.microseconds)
    if window != width:
        raise ContractError("invalid_channel_window")
    window = width
    places, digest = _read(histories, cutoff, window)
    dates, inputs, outcomes, counts = [], [], [], []
    for start, a, b in places.values():
        y = _joint(a, b)
        rows = np.flatnonzero(_supported(_contexts(y)) & np.isfinite(y))
        if len(rows) < _LEAST:
            raise ContractError("insufficient_channel_history")
        observed = tuple(int(np.isfinite(x[rows]).sum()) for x in (a, b))
        if min(observed) == 0:
            raise ContractError("unobserved_channel")
        dates.append((start - _EPOCH) / _YEAR + rows * (window / _YEAR))
        inputs.append(_inputs(_contexts(a)[rows], _contexts(b)[rows]))
        outcomes.append(y[rows])
        counts.append((len(rows), int(y[rows].sum()), *observed))

    fits = _fit(dates, inputs, outcomes, _RIDGE)
    return ChannelModel(
        _FORMAT, cutoff, window // _TICK, digest,
        tuple(
            ChannelPlace(name, *support, *(tuple(map(float, v)) for v in fit))
            for name, support, fit in zip(places, counts, fits)
        ),
    )


def forecast_channels(
    episodes, *, actors, as_of, model, place=None, namespace="local", access_tier="public"
):
    """Forecast the joint event in the next window with a model fitted by fit_channels.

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
    if ((cutoff - model.as_of) // _TICK) % model.window_us:
        raise ContractError("channel_grid_mismatch")
    named = {p.name: p for p in model.places}
    if place is None and len(named) == 1:
        place = model.places[0].name
    if not isinstance(place, str) or place not in named:
        raise ContractError("unknown_channel_place")

    def predict(a, b):
        t = np.array([(cutoff - _EPOCH) / _YEAR])
        return _probability(named[place], t, _inputs(a, b))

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
