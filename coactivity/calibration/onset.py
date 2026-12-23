"""Streaming implementation of the fixed two-timescale onset correction."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import json
import numpy as np
from .conserved import ConservedFeedback, MINIMUM, MAXIMUM
from .feedback import _unique_fields

SCHEMA = "onset-160-20-60-v2"
PERSISTENT, RECENT = 160.0, 20.0
DECAY = math.exp(-1.0 / 60)


def _clamp(x):
    return min(2.0, max(-2.0, x))


@dataclass(frozen=True)
class OnsetFeedback:
    """Issue before outcomes. Persist the returned checkpoint at each transition.

    Keep the panel order and prediction cutoff fixed. A missing day requires an
    explicit issue and advance with an all-false mask. Use a single active
    checkpoint per ordered panel and never load snapshots from untrusted sources.
    """

    prior: ConservedFeedback
    integral: float = 0.0
    recent: float = 0.0

    def __post_init__(self):
        if type(self.prior) is not ConservedFeedback:
            raise ValueError("Invalid underlying state")
        for x in (self.integral, self.recent):
            if (
                type(x) is not float
                or not -2.0 <= x <= 2.0
                or (self.last is None and x != 0)
            ):
                raise ValueError("Invalid onset memory")

    @classmethod
    def start(cls, width):
        return cls(ConservedFeedback.start(width))

    @property
    def last(self):
        return self.prior.last

    def _update_forecast(self, base):
        state = np.asarray(self.prior.pending.state)
        valid = (base > 0) & (base < 1)
        onset = valid & (state == 0)
        v = base * (1.0 - base)
        issued = base.copy()
        shift = max(-1.0 / 3.0, min(1.0 / 3.0, self.integral + self.recent))
        if shift:
            issued[onset] = np.clip(base[onset] + shift * v[onset], MINIMUM, MAXIMUM)
        return issued, valid, onset, v

    def issue(self, day, p, state):
        q, stored = self.prior.issue(day, p, state)
        pending = replace(self, prior=stored)
        return pending._update_forecast(q)[0], pending

    def forecast(self, day):
        return self._update_forecast(self.prior.forecast(day))[0]

    def advance(self, day, y, observed):
        # The two earlier stages continue to learn from their own forecasts.
        prior = self.prior.advance(day, y, observed)
        y = np.asarray(y, dtype=float)
        q, valid, onset, v = self._update_forecast(self.prior.forecast(day))
        paired = valid & observed
        starts = onset & observed
        total = float((y[paired] - q[paired]).sum())
        first = float((y[starts] - q[starts]).sum())
        d = (0.625 * total + 0.375 * first) / max(
            1.0, (1.0 / PERSISTENT + 1.0 / RECENT) * float(v[starts].sum())
        )
        return type(self)(
            prior,
            _clamp(self.integral + d / PERSISTENT),
            _clamp(DECAY * self.recent + d / RECENT),
        )

    def dumps(self):
        return json.dumps(
            dict(
                schema=SCHEMA,
                prior=json.loads(self.prior.dumps()),
                integral=self.integral,
                recent=self.recent,
            ),
            sort_keys=True,
            allow_nan=False,
        )

    @classmethod
    def loads(cls, text):
        d = json.loads(text, object_pairs_hook=_unique_fields)
        if (
            type(d) is not dict
            or set(d) != {"schema", "prior", "integral", "recent"}
            or d["schema"] != SCHEMA
        ):
            raise ValueError("Invalid onset checkpoint schema")
        return cls(
            ConservedFeedback.loads(json.dumps(d["prior"], allow_nan=False)),
            d["integral"],
            d["recent"],
        )
