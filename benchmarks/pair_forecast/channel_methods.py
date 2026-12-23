"""Estimators of the two-signal study. The package implements all_signals.

Every method forecasts the same joint outcome on the same rows, from the same
years and the same 64 earlier days. The first group reads only the joint record.
The others also read the two signals behind it, which each window already holds.
"""

from datetime import timedelta

import numpy as np
from scipy.special import expit

from coactivity.channels import _RIDGE, _YEAR, _fit, _probability, _season, fit_channels
import history_methods
from history_data import PULSE, RATE, STARTS, window
from history_sites import FIRST

DAY = timedelta(days=1)
JOINT = ("history", "mixture", "rare", "month", "local", "pooled_season", "state", "pooled_state")
METHODS = (*JOINT, "own_slopes", "all_signals", "channels_alone", "channels")


def years_of(day):
    return np.asarray(day) * (DAY / _YEAR)


def packaged(group, first, last, year):
    """fit_channels on the given calendar days. The first 64 of them are context."""
    first = max(int(first) - 64, 0)
    start = f"{FIRST + timedelta(days=first)}T00:00:00Z"
    width = len(str(len(group) - 1))
    histories = {
        str(i).zfill(width): dict(start=start, a=s["a"][first:last], b=s["b"][first:last])
        for i, s in enumerate(group)
    }
    cutoff = f"{year}-01-01T00:00:00Z"
    return fit_channels(histories, as_of=cutoff)


def _probabilities(parts, t, a, b):
    """Joint probability from the signals of both channels before each window."""
    signals, season, logits = {"a": a, "b": b}, _season(t), []
    for target, v in zip("abba", np.asarray(parts)):
        other = signals["b" if target == "a" else "a"]
        u = np.column_stack([signals[target], other[:, 1]])
        level, center, slopes = np.split(v, [5, 9])
        logits.append(season @ level + (u - center) @ slopes)
    # The logit of p q from the logits of p and q, exact for tiny products.
    first, second = (
        -np.logaddexp(np.logaddexp(-x, -y), -x - y) for x, y in (logits[:2], logits[2:])
    )
    return expit((first + second) / 2)


def factors(group, first, last, slope=10.0):
    """Four-factor research comparator, with channel-specific training support."""
    parts = [[] for _ in group]
    for target, given in (("a", None), ("b", "a"), ("b", None), ("a", "b")):
        times, inputs, outcomes = [], [], []
        other = "b" if target == "a" else "a"
        for s in group:
            ok = s["eligible"] & np.isfinite(s[target])
            if given is not None:
                ok &= s[given] == 1
            rows = first + np.flatnonzero(ok[first:last])
            begin = max(int(first) - 64, 0)
            times.append(timedelta(days=begin) / _YEAR + years_of(rows - begin))
            inputs.append(np.column_stack([s["s" + target][rows], s["s" + other][rows, 1]]))
            outcomes.append(s[target][rows])
        for result, fit in zip(parts, _fit(times, inputs, outcomes, np.array([1.0, 0.1, 1.0, 0.1]), slope)):
            result.append([round(float(v), 6) for v in np.concatenate(fit)])
    return parts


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
    # Check the selected implementation against the original direct design.
    # The fixed 20-year diagnostic uses the vectorized scorer beyond the CLI age limit.
    direct = packaged(group, first, last, year)
    for place, r, u, original in zip(direct.places, rows, sets["all_signals"][0], out["all_signals"]):
        np.testing.assert_allclose(_probability(place, years_of(r), u[r]), original, rtol=1e-8, atol=1e-10)
    alone = [factors([s], first, last)[0] for s in group]
    models = {"channels_alone": alone, "channels": factors(group, first, last)}
    for slope in sensitivity:
        models[f"slope_{slope}"] = factors(group, first, last, slope)
        u, ridge = sets["all_signals"]
        fits = _fit([years_of(t) for t in train], [a[t] for a, t in zip(u, train)], y, ridge, slope)
        out[f"direct_{slope}"] = [
            expit(history_methods.design(r) @ level + (a[r] - center) @ slopes)
            for (level, center, slopes), a, r in zip(fits, u, rows)
        ]
    for name, places in models.items():
        out[name] = [
            _probabilities(parts, years_of(r), s["sa"][r], s["sb"][r])
            for parts, s, r in zip(places, group, rows)
        ]
    return out
