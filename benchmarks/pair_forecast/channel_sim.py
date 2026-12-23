"""Two recorded signals with an exactly known joint probability for every day.

Given the previous states, signal c occurs with probability p_c. A Plackett
table with odds ratio `tie` joins the two, so the probability that drew each
joint day is exact. Ten places form a group and vary a little around it.
"""

import numpy as np

from history_sites import FIRST, STOP

DAYS, YEAR, GROUP = (STOP - FIRST).days, 365.2425, 10
SCENARIOS = {
    "chance": 990201,  # independent signals on a common calendar
    "common_cause": 990202,
    "persistent": 990203,
    "exclusive": 990204,  # the signals avoid each other
    "mixed_group": 990205,  # members share nothing
    "hidden_gaps": 990206,  # events hidden more often than their absence
    "level_changes": 990207,
    "near_zero": 990208,
    "common": 990209,  # frequent-event control
}


def plackett(p, q, tie):
    """Joint probability of two events with margins p and q and odds ratio tie."""
    s = 1 + (p + q) * (tie - 1)
    root = np.sqrt(s * s - 4 * tie * (tie - 1) * p * q)
    # The two equal forms lose digits in different places, the first for s < 0 only.
    return np.where(s > 0, 2 * tie * p * q / (abs(s) + root), (s - root) / (2 * (tie - 1) or 1))


def season(level, swing, phase, second):
    """Daily probabilities with a set mean and annual and half-year waves in log odds."""
    t = 2 * np.pi * np.arange(DAYS) / YEAR
    shape = swing * np.cos(t - phase) + second[0] * np.cos(2 * t - second[1])
    low, high = -20.0, 10.0
    for _ in range(50):
        mid = (low + high) / 2
        if np.mean(1 / (1 + np.exp(-mid - shape))) < level:
            low = mid
        else:
            high = mid
    return 1 / (1 + np.exp(-low - shape))


def parameters(name, rng):
    """Season and dependence of one group."""

    def draw(low, high):
        return np.exp(rng.uniform(np.log(low), np.log(high)))

    ranges = {"near_zero": ((0.01, 0.05), (0.003, 0.012)), "common": ((0.4, 0.6), (0.4, 0.6))}
    a, b = ranges.get(name, ((0.05, 0.5), (0.02, 0.1)))
    level = [draw(*a), draw(*b)]
    ties = {"exclusive": (0.05, 0.3), "near_zero": (1, 10), "common": (0.5, 4)}
    return dict(
        level=level,
        swing=rng.uniform(0.3, 2.5, 2),
        phase=rng.uniform(0, 2 * np.pi, 2),
        second=[(rng.uniform(0, 0.6), rng.uniform(0, 2 * np.pi)) for _ in range(2)],
        tie=1.0 if name == "chance" else draw(*ties.get(name, (2, 20))),
        stay=rng.uniform(0.4, 0.8, 2) if name in ("persistent", "hidden_gaps") else None,
    )


def draw(name, g, rng):
    """Two daily signals and the probability that both occur, given the past."""
    tie = g["tie"] if name == "chance" else g["tie"] * np.exp(rng.normal(0, 0.3))
    base = []
    for c in range(2):
        level = np.clip(g["level"][c] * np.exp(rng.normal(0, 0.4)), 1e-4, 0.8)
        swing = g["swing"][c] * np.exp(rng.normal(0, 0.1))
        p = season(level, swing, g["phase"][c] + rng.normal(0, 0.15), g["second"][c])
        if name == "level_changes" and c == 1:
            path, t = np.empty(DAYS), 0
            while t < DAYS:
                stop = t + 1 + int(rng.exponential(3 * YEAR))
                path[t:stop] = rng.normal(0, 0.8)
                t = stop
            odds = p / (1 - p) * np.exp(path)
            p = odds / (1 + odds)
        base.append(p)
    u = rng.random(DAYS)
    if g["stay"] is None:
        p, q = base
        both = plackett(p, q, tie)
        a = u < p
        b = (u < both) | ((u >= p) & (u < p + q - both))
        return a.astype(float), b.astype(float), both
    stay = np.clip(g["stay"] + rng.normal(0, 0.05, 2), 0.2, 0.9)
    enter = [np.minimum(p * (1 - s) / (1 - p), 0.95) for p, s in zip(base, stay)]
    a, b, both = np.zeros(DAYS, bool), np.zeros(DAYS, bool), np.empty(DAYS)
    for t in range(DAYS):
        p = stay[0] if t and a[t - 1] else enter[0][t]
        q = stay[1] if t and b[t - 1] else enter[1][t]
        both[t] = plackett(p, q, tie)
        a[t] = u[t] < p
        b[t] = u[t] < both[t] or p <= u[t] < p + q - both[t]
    return a.astype(float), b.astype(float), both


def record(name, a, b, rng):
    """Hide readings from the forecaster, separately in each signal."""
    out = []
    for x in (a, b):
        lost = rng.random(DAYS) < 0.02
        if name == "hidden_gaps":
            lost |= (x == 1) & (rng.random(DAYS) < rng.uniform(0.1, 0.4))
            for _ in range(rng.poisson(DAYS / YEAR)):
                start = rng.integers(DAYS)
                lost[start : start + rng.integers(20, 121)] = True
        out.append(np.where(lost, np.nan, x))
    return out


def group(name, seed, index):
    """Ten places: (recorded a, recorded b, a, b, true joint probability)."""
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(index + 1)[index])
    shared, members = parameters(name, rng), []
    for _ in range(GROUP):
        g = parameters(name, rng) if name == "mixed_group" else shared
        a, b, both = draw(name, g, rng)
        members.append((*record(name, a, b, rng), a, b, both))
    return members
