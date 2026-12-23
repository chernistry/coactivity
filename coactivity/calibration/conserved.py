"""Daily two-phase replay of the frozen repeat-family mass correction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
import json
import math

import numpy as np

from .feedback import Feedback, _row, _unique_fields

SCHEMA = "conserved-repeat-365-100-v1"
HORIZON = 365.0
PRIOR = 100.0
LIMIT = 1.0 / 3.0
DECAY = math.exp(-1.0 / HORIZON)
MINIMUM = math.nextafter(0.0, 1.0)
MAXIMUM = math.nextafter(1.0, 0.0)


def _state_codes(value, width):
    if np.ma.isMaskedArray(value):
        raise ValueError("Represent unknown state explicitly as -1")
    state = np.asarray(value)
    if (
        state.shape != (width,)
        or state.dtype.kind not in "biuf"
        or not np.all(np.isfinite(state) & (state >= -1) & (state == np.floor(state)))
    ):
        raise ValueError("Expected an aligned row of -1, 0 or positive integers")
    # The frozen correction only distinguishes unknown, onset and repeat.
    return tuple(int(x) for x in np.where(state < 0, -1, state > 0))


def _iso_date(value):
    if type(value) is not str:
        raise ValueError("Expected ISO calendar date")
    day = date.fromisoformat(value)
    if day.isoformat() != value:
        raise ValueError("Expected ISO calendar date")
    return day


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("Expected a finite checkpoint number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("Expected a finite checkpoint number") from exc
    if not math.isfinite(value):
        raise ValueError("Expected a finite checkpoint number")
    return value


def _reject_constant(value):
    raise ValueError("Invalid JSON numeric constant: " + value)


def _width(value):
    if type(value) is not int or not 1 <= value <= np.iinfo(np.intp).max:
        raise ValueError("Expected a positive integer panel width")
    return value


@dataclass(frozen=True)
class _PendingDay:
    day: date
    probability: tuple[float, ...]
    state: tuple[int, ...]


@dataclass(frozen=True)
class ConservedFeedback:
    """Keep one pending day's inputs and the four committed statistics.

    Issue without outcomes. Advance the returned checkpoint once using the
    same calendar day and day's completed outcomes. Gaps need explicit days.
    """

    pool: Feedback
    contrast: float = 0.0
    information: float = 0.0
    pending: _PendingDay | None = None

    def __post_init__(self):
        if type(self.pool) is not Feedback:
            raise ValueError("Invalid pooled checkpoint")
        _width(self.pool.width)
        if type(self.contrast) is not float or type(self.information) is not float:
            raise ValueError("Invalid contrast checkpoint number")
        if (
            not math.isfinite(self.contrast)
            or abs(self.contrast) > LIMIT
            or not 0 <= self.information <= self.pool.width * 0.25 + 1e-9
            or (self.pool.last is None and (self.contrast or self.information))
        ):
            raise ValueError("Impossible contrast checkpoint")
        if self.pending is not None:
            row = self.pending
            if type(row) is not _PendingDay:
                raise ValueError("Invalid pending day")
            self.pool._check(row.day)
            if (
                type(row.probability) is not tuple
                or len(row.probability) != self.width
                or any(
                    type(x) is not float or not (math.isnan(x) or 0 <= x <= 1)
                    for x in row.probability
                )
                or type(row.state) is not tuple
                or len(row.state) != self.width
                or any(type(x) is not int or x not in (-1, 0, 1) for x in row.state)
            ):
                raise ValueError("Invalid pending inputs")

    @property
    def width(self):
        return self.pool.width

    @property
    def last(self):
        return self.pool.last

    @classmethod
    def start(cls, width):
        return cls(Feedback(_width(width)))

    def _require_pending(self, day):
        if type(day) is not date or self.pending is None or self.pending.day != day:
            raise ValueError("Expected the currently pending calendar day")
        return self.pending

    def _daily(self, row):
        base = self.pool.issue(row.day, row.probability)
        result = base.copy()
        v = base * (1.0 - base)
        state = np.asarray(row.state)
        interior = (base > 0) & (base < 1)
        onset = interior & (state == 0)
        repeat = interior & (state >= 1)
        vo = float(v[onset].sum())
        vr = float(v[repeat].sum())
        repeat_weight = None
        if vo > 0.0 and vr > 0.0:
            repeat_weight = vo / (vo + vr)
            onset_weight = vr / (vo + vr)
            if self.contrast != 0.0:
                result[repeat] = np.clip(
                    base[repeat] + self.contrast * repeat_weight * v[repeat],
                    MINIMUM,
                    MAXIMUM,
                )
                result[onset] = np.clip(
                    base[onset] - self.contrast * onset_weight * v[onset],
                    MINIMUM,
                    MAXIMUM,
                )
        return result, v, repeat, repeat_weight

    def issue(self, day, p, state):
        """Return (forecast, pending checkpoint) without using outcomes."""
        if self.pending is not None:
            raise ValueError("Close the pending day before issuing another forecast")
        self.pool._check(day)
        row = _PendingDay(
            day,
            tuple(float(x) for x in _row(p, self.width)),
            _state_codes(state, self.width),
        )
        next_state = replace(self, pending=row)
        return next_state.forecast(day), next_state

    def forecast(self, day):
        """Reproduce the already issued forecast from a pending checkpoint."""
        return self._daily(self._require_pending(day))[0]

    def advance(self, day, y, observed):
        """Resolve a pending day, returning a committed checkpoint."""
        row = self._require_pending(day)
        target = _row(y, self.width)
        mask = _row(observed, self.width, mask=True)
        pool = self.pool.advance(day, row.probability, target, mask)
        result, v, repeat, repeat_weight = self._daily(row)
        score = information = 0.0
        if repeat_weight is not None:
            observed_repeat = repeat & mask
            info_r = float(v[observed_repeat].sum())
            score = float((target[observed_repeat] - result[observed_repeat]).sum())
            information = repeat_weight * info_r
        daily_information = DECAY * self.information + (1.0 - DECAY) * information
        penalty = (PRIOR / HORIZON) * self.contrast
        denominator = HORIZON * daily_information + PRIOR
        contrast = float(
            np.clip(self.contrast + (score - penalty) / denominator, -LIMIT, LIMIT)
        )
        return ConservedFeedback(pool, contrast, daily_information)

    def dumps(self):
        row = self.pending
        pending = (
            None
            if row is None
            else dict(
                day=row.day.isoformat(),
                probability=[None if math.isnan(x) else x for x in row.probability],
                state=list(row.state),
            )
        )
        return json.dumps(
            dict(
                schema=SCHEMA,
                width=self.width,
                last=self.last.isoformat() if self.last else None,
                pooled_offset=self.pool.offset,
                pooled_information=self.pool.information,
                contrast=self.contrast,
                information=self.information,
                pending=pending,
            ),
            allow_nan=False,
            sort_keys=True,
        )

    @classmethod
    def loads(cls, source):
        data = json.loads(
            source, object_pairs_hook=_unique_fields, parse_constant=_reject_constant
        )
        if (
            type(data) is not dict
            or set(data)
            != {
                "schema",
                "width",
                "last",
                "pooled_offset",
                "pooled_information",
                "contrast",
                "information",
                "pending",
            }
            or data["schema"] != SCHEMA
        ):
            raise ValueError("Invalid checkpoint schema")
        width = _width(data["width"])
        last = None if data["last"] is None else _iso_date(data["last"])
        pool = Feedback(
            width,
            last,
            _number(data["pooled_offset"]),
            _number(data["pooled_information"]),
        )
        pending = data["pending"]
        row = None
        if pending is not None:
            if (
                type(pending) is not dict
                or set(pending) != {"day", "probability", "state"}
                or type(pending["probability"]) is not list
                or type(pending["state"]) is not list
                or len(pending["probability"]) != width
                or len(pending["state"]) != width
            ):
                raise ValueError("Invalid pending checkpoint")
            row = _PendingDay(
                _iso_date(pending["day"]),
                tuple(
                    math.nan if x is None else _number(x)
                    for x in pending["probability"]
                ),
                tuple(pending["state"]),
            )
        return cls(pool, _number(data["contrast"]), _number(data["information"]), row)
