"""Daily joint outcomes with known probabilities over twenty-six simulated years.

This generator shares no code, seed or parameter with fit_rare.py, rare_stress.py,
simulation.py or stress.py. Each stream is one pair of processes on the calendar
of the public series. The scorer knows the probability used to draw every day.
The forecaster sees only outcomes that survived the simulated recording losses.
"""

import numpy as np

from history_sites import FIRST, STOP

DAYS = (STOP - FIRST).days
YEAR = 365.2425
STREAMS = 40
SCENARIOS = {
    "steady": 970101,
    "near_zero": 970102,
    "bursts": 970103,
    "level_changes": 970104,
    "gaps_and_hidden_events": 970105,
    "shared_clock": 970106,
    "narrow_season": 970107,
    "common": 970108,  # a frequent-event control, never part of a rare average
}


def annual(rng, low, high, *, swing=(0.5, 2.5)):
    """A smooth yearly cycle whose mean probability is log-uniform."""
    t = 2 * np.pi * np.arange(DAYS) / YEAR
    shape = rng.uniform(*swing) * np.cos(t - rng.uniform(0, 2 * np.pi))
    shape += rng.uniform(0, 0.7) * np.cos(2 * t - rng.uniform(0, 2 * np.pi))
    mean = np.exp(rng.uniform(np.log(low), np.log(high)))
    a, b = -20.0, 5.0  # solve for the level by bisection
    for _ in range(60):
        mid = (a + b) / 2
        if np.mean(1 / (1 + np.exp(-mid - shape))) < mean:
            a = mid
        else:
            b = mid
    return 1 / (1 + np.exp(-a - shape))


def level_path(rng):
    """Independent multipliers in regimes that last three years on average."""
    path = np.empty(DAYS)
    t = 0
    while t < DAYS:
        stop = t + 1 + int(rng.exponential(3 * YEAR))
        path[t:stop] = rng.normal(0, 0.8)
        t = stop
    return np.exp(path)


def draw(name, rng):
    """Return the drawn outcomes and the probability used on each day."""
    u = rng.random(DAYS)
    if name == "near_zero":
        q = annual(rng, 0.00005, 0.0008)
    elif name == "common":
        q = annual(rng, 0.15, 0.35, swing=(0, 1))
    elif name == "narrow_season":
        day = (np.arange(DAYS) - rng.uniform(0, YEAR)) % YEAR
        q = np.where(day < rng.uniform(14, 35), rng.uniform(0.05, 0.3), 0.0003)
    else:
        q = annual(rng, 0.002, 0.03)
    if name == "level_changes":
        odds = q / (1 - q) * level_path(rng)
        q = odds / (1 + odds)
    if name == "shared_clock":
        # Two conditionally independent processes run on one weekly schedule.
        peak = np.arange(DAYS) % 7 == rng.integers(7)
        a = np.minimum(np.sqrt(q) * np.where(peak, 2.2, 0.5), 0.95)
        v = rng.random(DAYS)
        return ((u < a) & (v < a)).astype(float), a * a
    if name == "bursts":
        stay = rng.uniform(0.25, 0.7)
        enter = np.minimum(q * (1 - stay) / (1 - q), 0.95)
        y = np.zeros(DAYS, dtype=bool)
        used = np.empty(DAYS)
        for t in range(DAYS):
            used[t] = stay if t and y[t - 1] else enter[t]
            y[t] = u[t] < used[t]
        return y.astype(float), used
    return (u < q).astype(float), q


def record(name, y, rng):
    """Hide outcomes from the forecaster. Scoring still uses every outcome."""
    lost = rng.random(DAYS) < 0.02
    if name == "gaps_and_hidden_events":
        lost |= (y == 1) & (rng.random(DAYS) < rng.uniform(0.2, 0.6))
        for _ in range(rng.poisson(1.5 * DAYS / YEAR)):
            start = rng.integers(DAYS)
            lost[start : start + rng.integers(20, 121)] = True
    return np.where(lost, np.nan, y)


def streams(name, count=STREAMS, seed=None):
    """Yield (recorded outcomes, true outcomes, true probabilities) per stream."""
    seed = SCENARIOS[name] if seed is None else seed
    for child in np.random.SeedSequence(seed).spawn(count):
        rng = np.random.default_rng(child)
        y, q = draw(name, rng)
        yield record(name, y, rng), y, q
