"""Daily, local, constant-state replay of the pooled 180-day correction."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
import math

import numpy as np

HORIZON = 180.0
PRIOR = 100.0
DECAY = math.exp(-1.0 / HORIZON)
LIMIT = math.log(1.5)
SCHEMA = "pooled-180-100-v1"


def _unique_fields(items):
    if len(items) != len(dict(items)):
        raise ValueError("Duplicate checkpoint field")
    return dict(items)


def _row(value, width, mask=False):
    if np.ma.isMaskedArray(value):
        raise ValueError("Represent gaps explicitly")
    x = np.asarray(value)
    if x.shape != (width,) or x.dtype.kind not in ("b" if mask else "biuf"):
        raise ValueError("Need a one-dimensional row of the declared width and type")
    if mask:
        return x
    if not np.all(np.isnan(x) | ((x >= 0) & (x <= 1))):
        raise ValueError("Out-of-range value")
    return x.astype(float, copy=False)


@dataclass(frozen=True)
class Feedback:
    """Store the last completed calendar day and two pooled statistics only.

    Keep the same ordered panel and prediction cutoff. Calling issue is pure.
    When closing the day pass the same upstream row to advance, once, then
    persist the returned checkpoint. Missing days require all-false masks.
    """

    width: int
    last: date | None = None
    offset: float = 0.0
    information: float = 0.0

    def __post_init__(self):
        if type(self.width) is not int or self.width <= 0:
            raise ValueError("Expected a positive integer width")
        if self.last is not None and type(self.last) is not date:
            raise ValueError("Use a date without a time of day")
        for value in (self.offset, self.information):
            if type(value) is not float or not math.isfinite(value):
                raise ValueError("Invalid checkpoint number")
        if (
            abs(self.offset) > LIMIT
            or not 0 <= self.information <= self.width * 0.25 + 1e-9
        ):
            raise ValueError("Impossible feedback state")
        if self.last is None and (self.offset or self.information):
            raise ValueError("Nonneutral initial state")

    def _check(self, day):
        if type(day) is not date or (
            self.last is not None and (day - self.last).days != 1
        ):
            raise ValueError("Use consecutive calendar dates, including missing days")

    def issue(self, day, p):
        """Issue today's forecasts without supplying any outcomes."""
        self._check(day)
        q = _row(p, self.width).copy()
        if self.offset:
            supported = (q > 0) & (q < 1)
            x = q[supported]
            a = math.exp(self.offset) * x
            q[supported] = np.clip(
                a / (1.0 - x + a), math.nextafter(0.0, 1.0), math.nextafter(1.0, 0.0)
            )
        return q

    def advance(self, day, p, y, observed):
        """Return a new state after resolving the complete observed pairs."""
        q = self.issue(day, p)
        base = _row(p, self.width)
        target = _row(y, self.width)
        mask = _row(observed, self.width, mask=True)
        if np.any(mask & np.isnan(target)) or not np.all(
            np.isnan(target) | (target == 0) | (target == 1)
        ):
            raise ValueError("Expected binary outcomes and resolved observations")
        ok = (base > 0) & (base < 1) & mask
        u = base[ok]
        info = float(DECAY * self.information + (1.0 - DECAY) * np.sum(u * (1.0 - u)))
        residual = np.sum(target[ok] - q[ok])
        update = (residual - (PRIOR / HORIZON) * self.offset) / (HORIZON * info + PRIOR)
        return Feedback(
            self.width, day, float(np.clip(self.offset + update, -LIMIT, LIMIT)), info
        )

    def dumps(self):
        return json.dumps(
            dict(
                schema=SCHEMA,
                width=self.width,
                last=self.last.isoformat() if self.last else None,
                offset=self.offset,
                information=self.information,
            ),
            allow_nan=False,
            sort_keys=True,
        )

    @classmethod
    def loads(cls, source):
        obj = json.loads(source, object_pairs_hook=_unique_fields)
        if (
            type(obj) is not dict
            or set(obj) != {"schema", "width", "last", "offset", "information"}
            or obj["schema"] != SCHEMA
        ):
            raise ValueError("Invalid checkpoint schema")
        last = obj["last"]
        if last is not None:
            if type(last) is not str:
                raise ValueError("Invalid calendar date")
            last = date.fromisoformat(last)
            if last.isoformat() != obj["last"]:
                raise ValueError("Expected ISO calendar date")
        return cls(obj["width"], last, obj["offset"], obj["information"])
