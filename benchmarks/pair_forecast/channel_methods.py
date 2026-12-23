"""Estimators of the two-signal study. The candidate is coactivity.channels itself.

Every method forecasts the same joint outcome on the same rows, from the same
years and the same 64 earlier days. The first group reads only the joint record.
The others also read the two signals behind it, which each window already holds.
"""

from datetime import timedelta

import numpy as np
from scipy.special import expit

from coactivity.channels import _fit_channels, _RIDGE, _YEAR, _fit, _probabilities, fit_channels
import history_methods
from history_data import PULSE, RATE, STARTS, window
from history_sites import FIRST

DAY = timedelta(days=1)
JOINT = ("history", "mixture", "rare", "month", "local", "pooled_season", "state", "pooled_state")
METHODS = (*JOINT, "own_slopes", "all_signals", "channels_alone", "channels")


def years_of(day):
    return np.asarray(day) * (DAY / _YEAR)


def packaged(group, first, last, year, slope=None):
    """fit_channels on the given calendar days. The first 64 of them are context."""
    first = max(int(first) - 64, 0)
    start = f"{FIRST + timedelta(days=first)}T00:00:00Z"
    width = len(str(len(group) - 1))
    histories = {
        str(i).zfill(width): dict(start=start, a=s["a"][first:last], b=s["b"][first:last])
        for i, s in enumerate(group)
    }
    cutoff = f"{year}-01-01T00:00:00Z"
    if slope is None:
        return fit_channels(histories, as_of=cutoff)
    return _fit_channels(histories, cutoff, DAY, slope)


def predict(group, year, years, rows, *, sensitivity=()):
    """Map each method to one probability vector per stream, at `rows`."""
    old = history_methods.predict(group, year, years, rows)
    out = {m: old[m] for m in JOINT}
    train = [window(s, year, years) for s in group]
    y = [s["y"][t] for s, t in zip(group, train)]
    sets = {
        "own_slopes": ([s["inputs"][:, [RATE, PULSE]] for s in group], _RIDGE[:2]),
        "all_signals": (
            [np.column_stack([s["inputs"][:, [RATE, PULSE]], s["run"], s["sa"], s["sb"]]) for s in group],
            np.concatenate([_RIDGE[:3]] * 3),
        ),
    }
    for name, (inputs, ridge) in sets.items():
        fits = _fit([years_of(t) for t in train], [u[t] for u, t in zip(inputs, train)], y, ridge)
        out[name] = [
            expit(history_methods.design(r) @ level + (u[r] - center) @ slopes)
            for (level, center, slopes), u, r in zip(fits, inputs, rows)
        ]
    first, last = STARTS[year - years - 2000], STARTS[year - 2000]
    alone = [packaged([s], first, last, year).places[0] for s in group]
    models = {"channels_alone": alone, "channels": packaged(group, first, last, year).places}
    for slope in sensitivity:
        models[f"slope_{slope}"] = packaged(group, first, last, year, slope).places
    for name, places in models.items():
        out[name] = [
            _probabilities(p.parts, years_of(r), s["sa"][r], s["sb"][r])
            for p, s, r in zip(places, group, rows)
        ]
    return out
