"""Compared estimators for a year of daily forecasts from 1 to 10 earlier years.

Every method reads the same resolved, supported rows before the first of January
of the target year and the same 64 windows before each target. The pooled
methods also read the same years of the other streams in a declared group.
All constants were fixed on development streams. See the frozen protocol.
"""

import numpy as np
from scipy.special import expit

from history_data import MONTH, NETWORK, PULSE, RATE, STARTS, window

YEAR = 365.2425
ORDER = 2  # annual and half-year harmonics
SEASON = 1.5  # prior SD of an annual coefficient, one quarter of it for half-year
LEVEL, SHIFT = 2.0, 0.3  # SD of stream deviations in level and in the season
RIDGE = np.array([1.0, 0.1, 1.0])  # slope precision for rate, pulse and network
HALF_LIFE = 4.0  # years, only for the forgetting variants
WIDTH = 15.0  # days, the day-of-year window of Brooks, Doswell and Kay (2003)
PSEUDO = 30  # days at the site rate, as in 0.6.0

STATE, NETWORK_ONLY, FULL = (RATE, PULSE), (NETWORK,), (RATE, PULSE, NETWORK)
SINGLE = {
    "season": {},
    "season_forget": dict(half_life=HALF_LIFE),
    "season_network": dict(columns=NETWORK_ONLY),
    "state": dict(columns=STATE),
    "state_forget": dict(columns=STATE, half_life=HALF_LIFE),
    "state_network": dict(columns=FULL),
}
POOLED = {
    "pooled_season": {},
    "pooled_state": dict(columns=STATE),
    "pooled_state_network": dict(columns=FULL),
}


def design(day):
    k = np.arange(1, ORDER + 1)
    angle = 2 * np.pi * (np.asarray(day, float)[:, None] / YEAR) * k
    return np.column_stack([np.ones(len(angle)), np.cos(angle), np.sin(angle)])


def newton(x, y, edges, shared, stream=None, weight=None):
    """Penalized logistic fit with optional stream deviations on leading columns.

    `shared` and `stream` hold prior precisions. One Jeffreys pseudo-outcome
    anchors the shared intercept. Deviations are eliminated block by block.
    """
    n, m = x.shape
    q = 0 if stream is None else len(stream)
    count = len(edges)
    group = np.repeat(np.arange(count), np.diff(np.append(edges, n)))
    v = np.ones(n) if weight is None else weight
    w, d = np.zeros(m), np.zeros((count, q))
    w[0] = np.log(v @ y + 0.5) - np.log(v @ (1 - y) + 0.5)

    def objective(w, d):
        f = x @ w + (x[:, :q] * d[group]).sum(1)
        value = v @ (np.logaddexp(0, f) - y * f) + np.logaddexp(0, w[0]) - w[0] / 2
        value += (shared * w**2).sum() / 2
        return value + ((stream * d**2).sum() / 2 if q else 0), f

    value, f = objective(w, d)
    for _ in range(200):
        p, z = expit(f), expit(w[0])
        r, c = v * (p - y), v * p * (1 - p)
        g = x.T @ r + shared * w
        g[0] += z - 0.5
        h = (x * c[:, None]).T @ x + np.diag(shared)
        h[0, 0] += z * (1 - z)
        if q:
            gd = np.add.reduceat(x[:, :q] * r[:, None], edges) + stream * d
            outer = (x[:, :q] * c[:, None])[:, :, None] * x[:, None, :]
            cross = np.add.reduceat(outer.reshape(n, -1), edges).reshape(count, q, m)
            block = cross[:, :, :q] + np.diag(stream)
            inv = np.linalg.solve(block, np.concatenate([cross, gd[:, :, None]], 2))
            h = h - np.einsum("sqi,sqj->ij", cross, inv[:, :, :m])
            sw = np.linalg.solve(h, g - np.einsum("sqi,sq->i", cross, inv[:, :, m]))
            sd = inv[:, :, m] - inv[:, :, :m] @ sw
            gain = g @ sw + (gd * sd).sum()
        else:
            sw, sd = np.linalg.solve(h, g), 0.0
            gain = g @ sw
        if gain < 1e-9:
            return w, d
        t = 1.0
        while True:
            trial, ahead = objective(w - t * sw, d - t * sd)
            if trial <= value - 1e-4 * t * gain or t < 1e-9:
                break
            t /= 2
        w, d, value, f = w - t * sw, d - t * sd, trial, ahead
    raise RuntimeError("no convergence")


def fit(days, inputs, outcomes, *, columns=(), pooled=False, half_life=None, stop=None):
    """Return one (day, inputs) -> logit function per stream."""
    columns = list(columns)
    k = np.arange(1.0, ORDER + 1) ** 4
    season = np.concatenate([k, k])
    shared = np.concatenate([[0.0], season / SEASON**2])
    stream = np.concatenate([[1 / LEVEL**2], season / SHIFT**2]) if pooled else None
    edges = np.concatenate([[0], np.cumsum([len(y) for y in outcomes])[:-1]])
    y, day = np.concatenate(outcomes), np.concatenate(days)
    base, q = design(day), 1 + 2 * ORDER
    weight = None if half_life is None else 0.5 ** ((stop - day) / (YEAR * half_life))
    centers = [z.mean(0) for z in inputs]
    z = np.concatenate([a - b for a, b in zip(inputs, centers)])
    while True:  # drop slopes that would turn negative
        x = np.column_stack([base, z[:, columns]])
        w, d = newton(x, y, edges, np.append(shared, RIDGE[columns]), stream, weight)
        bad = [c for c, b in zip(columns, w[q:]) if b < 0]
        if not bad:
            break
        columns = [c for c in columns if c not in bad]
    if not pooled:
        d = np.zeros((len(edges), q))
    return [
        lambda t, u, b=w[:q] + g, m=m: design(t) @ b + (u[:, columns] - m[columns]) @ w[q:]
        for g, m in zip(d, centers)
    ]


def month_rate(day, y):
    """The 0.6.0 reference: 30 pseudo-days per calendar month at the site rate."""
    site = (y.sum() + 0.5) / (len(y) + 1)
    n = np.bincount(MONTH[day], minlength=13)
    k = np.bincount(MONTH[day], weights=y, minlength=13)
    return ((k + PSEUDO * site) / (n + PSEUDO))[MONTH]


def kernel_rate(day, y):
    """Gaussian day-of-year weights, then the same 30 pseudo-days."""
    site = (y.sum() + 0.5) / (len(y) + 1)
    sharp = (YEAR / (2 * np.pi * WIDTH)) ** 2
    grid = np.arange(366)
    gap = 2 * np.pi * (grid[:, None] - day) / YEAR
    w = np.exp(sharp * (np.cos(gap) - 1))  # close to Gaussian, but periodic
    rate = (w @ y + PSEUDO * site) / (w.sum(1) + PSEUDO)
    return np.interp(np.arange(len(MONTH)) % YEAR, grid, rate, period=YEAR)


def monthly_network(day, y, frozen, rows):
    """The 0.6.0 adjusted network. Months under 32 rows use the site-wide map."""
    from coactivity.rare import fit_rare_calibration

    when = "2000-01-01T00:00:00Z"  # recorded in the map, unused by its arithmetic
    site = float((y.sum() + 0.5) / (len(y) + 1))
    whole = fit_rare_calibration(frozen[day], y, as_of=when)
    out = np.empty(len(rows))
    for month in np.unique(MONTH[rows]):
        old, new = MONTH[day] == month, MONTH[rows] == month
        cell = whole
        if old.sum() >= 32:
            cell = fit_rare_calibration(frozen[day][old], y[old], as_of=when, prior_rate=site)
        out[new] = cell.calibrate(frozen[rows][new])
    return out


def predict(group, year, years, rows):
    """Map each method to one probability vector per stream, at `rows`."""
    train = [window(s, year, years) for s in group]
    y = [s["y"][t] for s, t in zip(group, train)]
    z = [s["inputs"][t] for s, t in zip(group, train)]
    stop = STARTS[year - 2000]
    out = {
        "history": [expit(s["inputs"][r, RATE]) for s, r in zip(group, rows)],
        "mixture": [s["mixture"][r] for s, r in zip(group, rows)],
        "rare": [expit(s["inputs"][r, NETWORK]) for s, r in zip(group, rows)],
        "month": [month_rate(t, a)[r] for t, a, r in zip(train, y, rows)],
        "kernel": [kernel_rate(t, a)[r] for t, a, r in zip(train, y, rows)],
        "local": [
            monthly_network(t, a, expit(s["inputs"][:, NETWORK]), r)
            for s, t, a, r in zip(group, train, y, rows)
        ],
    }
    for name, kw in SINGLE.items():
        fits = [fit([t], [u], [a], stop=stop, **kw)[0] for t, u, a in zip(train, z, y)]
        out[name] = [expit(f(r, s["inputs"][r])) for f, s, r in zip(fits, group, rows)]
    for name, kw in POOLED.items():
        fits = fit(train, z, y, pooled=True, **kw)
        out[name] = [expit(f(r, s["inputs"][r])) for f, s, r in zip(fits, group, rows)]
    return out
