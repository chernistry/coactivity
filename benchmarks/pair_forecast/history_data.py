"""Daily joint outcomes from public weather and river archives, one row per day.

Weather: maximum temperature >= 25 C and precipitation >= 25 mm at one station,
the target of the 0.6.0 study. Rivers: daily mean flow at two gauges with
different HUC8 codes, each at or above its own high-flow level for 2000-2009.
One gauge of a pair can still lie downstream of the other (see nested.py).
"""

from datetime import date, timedelta
import hashlib

import numpy as np

from history_sites import FIRST, STOP, flow

LENGTH, SUPPORT, RECENT = 64, 32, 8
HIGH = 0.975  # quantile of the 2000-2009 daily flow at each gauge
YEARS = np.arange(2000, 2027)
STARTS = np.array([(date(y, 1, 1) - FIRST).days for y in YEARS])
MONTH = np.array([(FIRST + timedelta(days=k)).month for k in range((STOP - FIRST).days)])
RATE, PULSE, NETWORK = range(3)  # columns of a stream's inputs


def weather(folder, station, stop=STOP):
    from ghcn import daily, joint

    raw = (folder / f"{station}.dly").read_bytes()
    _, _, high, rain = daily(raw.decode("ascii"), station, stop, return_channels=True)
    return joint(high, rain)


def river(folder, pair, stop=STOP):
    """A gauge below its level resolves the pair even if the other is absent."""
    above = []
    for site in pair:
        level = flow((folder / f"{site}.rdb").read_bytes(), stop)
        early = level[: STARTS[10]]
        cut = np.quantile(early[np.isfinite(early)], HIGH, method="higher")
        above.append(np.where(np.isnan(level), np.nan, level >= cut))
    a, b = above
    return np.where((a == 0) | (b == 0), 0.0, np.where((a == 1) & (b == 1), 1.0, np.nan))


def digest(y):
    text = "".join("?" if np.isnan(v) else str(int(v)) for v in y)
    return hashlib.sha256(text.encode()).hexdigest()


def contexts(y):
    """Align each day with its 64 earlier days and apply the 0.6.0 refusal rules."""
    x = np.full((len(y), LENGTH), np.nan)
    x[LENGTH:] = np.lib.stride_tricks.sliding_window_view(y[:-1], LENGTH)
    seen = np.isfinite(x)
    eligible = (seen.sum(1) >= SUPPORT) & seen[:, -RECENT:].any(1)
    eligible[:LENGTH] = False
    return x, eligible


def stream(y, mixture_from=2020):
    """Everything a compared method may read about one stream, by calendar day."""
    from coactivity.online import online_predictions
    from coactivity.rare import _predict

    x, eligible = contexts(y)
    one = x == 1
    k, n = one.sum(1), np.isfinite(x).sum(1)
    age = np.where(one, np.arange(LENGTH - 1, -1, -1), np.inf).min(1)
    inputs = np.column_stack(
        [np.log(k + 0.5) - np.log(n - k + 0.5), 0.5**age, np.full(len(y), np.nan)]
    )
    p = _predict(x[eligible])
    inputs[eligible, NETWORK] = np.log(p) - np.log1p(-p)
    late = eligible & (np.arange(len(y)) >= STARTS[mixture_from - 2000])
    mixture = np.full(len(y), np.nan)
    mixture[late] = online_predictions(x[late])["mixture"]
    return dict(
        y=y,
        eligible=eligible,
        usable=eligible & np.isfinite(y),
        inputs=inputs,
        mixture=mixture,
    )


def between(mask, first, last):
    """Row numbers where mask holds from 1 January `first` to before `last`."""
    a, b = STARTS[first - 2000], STARTS[last - 2000]
    return a + np.flatnonzero(mask[a:b])


def window(data, year, years):
    """Resolved, supported rows in the given number of years before `year`."""
    return between(data["usable"], year - years, year)
