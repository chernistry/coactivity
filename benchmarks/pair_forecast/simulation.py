"""Independent binary channel simulators with known latent joint outcomes."""

import numpy as np

REGIMES = ("independent", "shared_clock", "bursts", "switching", "refractory", "echo")


def generate(
    seed, count, begin, length, shift=False, *, periods=None, selective_outage=None
):
    """Split at the stream level. Test targets are also later in simulated time."""
    rng = np.random.default_rng(seed)
    if periods is None:
        periods = [5, 7, 13, 19] if shift else [4, 8, 12, 16]
    if selective_outage is None:
        selective_outage = shift
    times = np.arange(begin + length)
    out = []
    for i in range(count):
        group = REGIMES[i % len(REGIMES)]
        phase = rng.uniform(-np.pi, np.pi)
        level = rng.uniform(0.06, 0.58)
        period = int(rng.choice(periods))
        clock = 0.5 + 0.5 * np.cos(2 * np.pi * times / period + phase)
        pa, pb = rng.uniform(0.06, 0.24, 2)
        latent = np.zeros(len(times), dtype=bool)
        both = np.zeros(len(times), dtype=bool)
        a = np.zeros(len(times), dtype=bool)
        b = np.zeros(len(times), dtype=bool)
        for j in times:
            rate = level
            prev = j > 0 and both[j - 1]
            if group == "shared_clock":
                rate = level * 0.24 + 0.76 * clock[j] ** 2
            elif group == "bursts":
                rate = 0.85 if prev else 0.35 * level
            elif group == "switching":
                latent[j] = (j > 0 and latent[j - 1]) != (rng.random() < 0.06)
                rate = 0.81 if latent[j] else 0.05
            elif group == "refractory":
                rate = 0.01 if prev else 0.3 + 0.75 * level
            elif group == "echo":
                rate = 0.9 if j >= period and both[j - period] else 0.4 * level
            if shift and j >= begin and group in ("bursts", "refractory", "switching"):
                rate = 1 - rate
            shared = rng.random() < rate
            a[j] = shared or rng.random() < pa
            b[j] = shared or rng.random() < pb
            both[j] = a[j] and b[j]
        missing_rate = rng.uniform(0.03, 0.42)
        missing = rng.random(len(times)) < missing_rate
        if selective_outage:
            missing = missing | (both & (rng.random(len(times)) < 0.35))
        # Both channels have a joint outage. Targets are scored separately
        # against simulator truth, including outcomes masked in later contexts.
        history = np.where(missing, np.nan, both.astype(float))
        for j in range(begin, begin + length):
            x = history[j - 64 : j]
            support = np.isfinite(x).sum()
            include = support >= 32 and np.isfinite(x[-8:]).any()
            out.append((x, float(both[j]), i, group, include))
    x, y, stream, family, ok = map(np.asarray, zip(*out))
    return x[ok], y[ok], stream[ok], family[ok], len(x)
