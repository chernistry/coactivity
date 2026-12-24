"""One-year continuation calibration for comparable daily process signals.

Estimate repeat risk from training transitions only. Retain the direct
joint prediction for onsets and warm months, and with the peers rule also
for poorly supported peers.
"""

from __future__ import annotations

from calendar import monthrange
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.special import expit

from . import channels
from .forecast import LENGTH, _forecast
from .provenance import content_hash
from .schema import ContractError, Record, _label, utc_timestamp

_FORMAT = "pair-continuation-v1"
_DAY = timedelta(days=1)


def _check_cut(cut):
    if cut.year < 3 or cut != datetime(cut.year, 1, 1, tzinfo=timezone.utc):
        raise ContractError("expected_january_cutoff")


@dataclass(frozen=True)
class Transitions(Record):
    """Monthly usable targets and joint hits, plus annual repeat counts."""

    name: str
    days: tuple[int, ...]
    hits: tuple[int, ...]
    opportunities: int
    repeats: int

    def __post_init__(self):
        _label(self.name, "channel_place")
        for key in ("days", "hits"):
            seq = getattr(self, key)
            if (
                not isinstance(seq, (list, tuple))
                or len(seq) != 12
                or not all(type(v) is int and 0 <= v <= 31 for v in seq)
            ):
                raise ContractError("invalid_month_counts")
            object.__setattr__(self, key, tuple(seq))
        if any(k > n for k, n in zip(self.hits, self.days)):
            raise ContractError("invalid_month_counts")
        n, k = self.opportunities, self.repeats
        if (
            type(n) is not int
            or type(k) is not int
            or not 0 <= k <= min(n, sum(self.hits))
            or n - k > sum(self.days) - sum(self.hits)
        ):
            raise ContractError("invalid_transition_counts")


@dataclass(frozen=True)
class ContinuationModel(Record):
    """A direct fit and the training counts used to calibrate repeat risk."""

    format: str
    base: channels.ChannelModel
    counts: tuple[Transitions, ...]

    def __post_init__(self):
        if self.format != _FORMAT:
            raise ContractError("unknown_continuation_model")
        try:
            if isinstance(self.base, Mapping):
                object.__setattr__(self, "base", channels.ChannelModel(**self.base))
            if not isinstance(self.counts, (list, tuple)):
                raise ContractError("invalid_continuation_counts")
            rows = tuple(
                Transitions(**c) if isinstance(c, Mapping) else c for c in self.counts
            )
        except TypeError:
            raise ContractError("invalid_continuation_model") from None
        if (
            type(self.base) is not channels.ChannelModel
            or self.base.window_us != 86_400_000_000
        ):
            raise ContractError("expected_daily_channel_model")
        _check_cut(self.base.as_of)
        limits = [monthrange(self.base.as_of.year - 1, m)[1] for m in range(1, 13)]
        if len(rows) != len(self.base.places):
            raise ContractError("invalid_continuation_counts")
        for c, p in zip(rows, self.base.places):
            if (
                type(c) is not Transitions
                or c.name != p.name
                or sum(c.days) != p.windows
                or sum(c.hits) != p.joint
                or any(n > cap for n, cap in zip(c.days, limits))
                or abs(c.opportunities - p.joint) > sum(limits) - p.windows + 1
            ):
                raise ContractError("invalid_continuation_counts")
        object.__setattr__(self, "counts", rows)


def fit_continuation(histories, *, as_of):
    """Fit on a calendar year ending January 1 at 00:00 UTC plus 64 context days.

    Use the fit_channels input format with one daily series per place. Supply
    comparable processes only. Peers contribute training counts, never current
    observations. With the peers rule of forecast_continuation a single place
    always falls back to its direct model.
    """
    cut = utc_timestamp(as_of)
    _check_cut(cut)
    places, digest = channels._read(histories, cut, _DAY)
    start = cut.replace(year=cut.year - 1)
    months = np.repeat(
        np.arange(12), [monthrange(start.year, m)[1] for m in range(1, 13)]
    )
    counts = []
    for name, (begin, a, b) in places.items():
        if begin != start - LENGTH * _DAY:
            raise ContractError("expected_one_year_and_context")
        y = channels._joint(a, b)
        rows = np.flatnonzero(
            channels._supported(channels._contexts(y)) & np.isfinite(y)
        )
        m = months[rows - LENGTH]
        post = rows[y[rows - 1] == 1]
        counts.append(
            Transitions(
                name,
                np.bincount(m, minlength=12).tolist(),
                np.bincount(m[y[rows] == 1], minlength=12).tolist(),
                len(post),
                int(y[post].sum()),
            )
        )
    base = channels.fit_channels(
        {name: dict(start=s, a=a, b=b) for name, (s, a, b) in places.items()}, as_of=cut
    )
    if digest != base.history_sha256:
        raise ContractError("channel_history_mismatch")
    return ContinuationModel(_FORMAT, base, tuple(counts))


def _replace(here, month, previous, repeat, direct):
    """Use the repeat rate on the day after an event in a month that had none."""
    cold = (np.asarray(here.days) >= 14) & (np.asarray(here.hits) == 0)
    return np.where(cold[np.asarray(month) - 1] & (previous == 1), repeat, direct)


def _simple_rates(counts):
    """Repeat rate of each place, pulled toward a level shared by the group.

    The log odds of a repeat are one shared level plus a deviation per place with
    prior N(0, 1). The level itself has the weight of one day, half of it a repeat.
    """
    rows = sorted(counts, key=lambda c: c.name)  # the same sums for any loaded order
    n = np.array([c.opportunities for c in rows], dtype=float)
    k = np.array([c.repeats for c in rows], dtype=float)
    level, shift = 0.0, np.zeros(len(rows))
    near = max(1e-10, 1e-12 * len(rows))  # rounding in the sums grows with the group
    for _ in range(100):
        p, q = expit(level + shift), expit(level)
        spread = n * p * (1 - p)
        slope = n * p - k + shift
        # One Newton step. Only the level is tied to all places, so solve it first.
        top = (n * p - k).sum() + q - 0.5 - (spread * slope / (spread + 1)).sum()
        a = top / (q * (1 - q) + (spread / (spread + 1)).sum())
        b = (slope - spread * a) / (spread + 1)
        level -= np.clip(a, -2, 2)
        shift -= np.clip(b, -2, 2)
        if max(abs(a), np.abs(b).max()) < near:
            return dict(zip((c.name for c in rows), expit(level + shift).tolist()))
    raise ContractError("continuation_fit_failed")


def _adjust(counts, site, month, previous, direct, weight=None):
    """Recalibrate an eligible repeat only when peers show robust persistence."""
    here = counts[site]
    peers = [c for j, c in enumerate(counts) if j != site and c.opportunities]
    if len(peers) < 2 or 20 * sum(sum(c.hits) for c in counts) > sum(
        sum(c.days) for c in counts
    ):
        return direct
    total = sum(c.opportunities for c in peers)
    events = sum(c.repeats for c in peers)
    rate = (events + 0.5) / (total + 1)
    # A loaded model may list aligned places and counts in any order.
    # Canonical order fixes both the busiest-peer tie and the variance sum.
    peers.sort(key=lambda c: c.name)
    busiest = max(peers, key=lambda c: c.opportunities)
    rest = total - busiest.opportunities
    if (
        rest < 20
        or rate < 1 / 3
        or (events - busiest.repeats + 0.5) / (rest + 1) <= 1 / 3
    ):
        return direct
    if weight is None:
        rates = [(c.repeats + 0.5) / (c.opportunities + 1) for c in peers]
        strength = rate * (1 - rate) / max(float(np.var(rates)), 1e-12) - 1
        weight = min(32.0, max(2.0, strength))
    repeat = (here.repeats + weight * rate) / (here.opportunities + weight)
    return _replace(here, month, previous, repeat, direct)


def forecast_continuation(
    episodes,
    *,
    actors,
    as_of,
    model,
    place=None,
    rule="peers",
    namespace="local",
    access_tier="public",
):
    """Forecast the next UTC day in the year of the fit from 64 daily windows.

    Both rules use the same model and replace the direct forecast only on the day
    after a joint event, in a month that had at least 14 usable days and no joint
    event in the training year. "peers" does so if joint events are rare in the
    group (at most 5% of usable days) and other places show enough repeats. It
    pulls the repeat rate of the place toward theirs. "simple" always does so and
    pulls it toward the average of the group. "simple" was more accurate on the
    rivers of research/fresh-rivers.md, which took no part in the design. "peers"
    stays the default, so results of 0.7.0 do not change.
    """
    if type(model) is not ContinuationModel:
        raise ContractError("expected_continuation_model")
    if rule not in ("peers", "simple"):
        raise ContractError("unknown_continuation_rule")
    cut = utc_timestamp(as_of)
    if cut < model.base.as_of:
        raise ContractError("future_channel_model")
    if cut.year != model.base.as_of.year:
        raise ContractError("stale_channel_model")
    if (cut - model.base.as_of) % _DAY:
        raise ContractError("channel_grid_mismatch")
    names = [p.name for p in model.base.places]
    if place is None and len(names) == 1:
        place = names[0]
    if not isinstance(place, str) or place not in names:
        raise ContractError("unknown_channel_place")
    site = names.index(place)

    def predict(a, b):
        t = np.array([(cut - channels._EPOCH) / channels._YEAR])
        direct = channels._probability(
            model.base.places[site], t, channels._inputs(a, b)
        )
        last = channels._joint(a, b)[:, -1]
        if rule == "simple":
            repeat = _simple_rates(model.counts)[place]
            return _replace(model.counts[site], cut.month, last, repeat, direct)
        return _adjust(model.counts, site, cut.month, last, direct)

    descriptor = dict(format=_FORMAT, model_sha256=content_hash(model), place=place)
    if rule != "peers":  # the default rule keeps the parameter digest of 0.7.0
        descriptor["rule"] = rule
    return _forecast(
        episodes,
        actors=actors,
        as_of=cut,
        namespace=namespace,
        access_tier=access_tier,
        descriptor=descriptor,
        predict=predict,
        operation="forecast_continuation",
        width=_DAY,
        signals=True,
    )
