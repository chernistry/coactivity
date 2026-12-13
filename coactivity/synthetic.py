"""Seeded synthetic activity series with a planted group of coordinated accounts.

Every account is a 0/1 series on a regular time grid. Background accounts
switch between active and inactive independently. Accounts in the planted
group follow one shared on/off process, each with a small random lag and
random flips, plus a little independent activity of their own.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def _two_state_chain(
    rng: np.random.Generator, n_steps: int, p_on: float, p_off: float
) -> np.ndarray:
    """Binary Markov chain: P(off->on)=p_on, P(on->off)=p_off per step."""
    out = np.empty(n_steps, dtype=bool)
    state = rng.random() < p_on / (p_on + p_off)
    draws = rng.random(n_steps)
    for t in range(n_steps):
        if state:
            if draws[t] < p_off:
                state = False
        elif draws[t] < p_on:
            state = True
        out[t] = state
    return out


def generate_activity(
    n_accounts: int = 20,
    group_size: int = 5,
    n_steps: int = 1440,
    freq: str = "1min",
    seed: int = 0,
    max_group_lag: int = 2,
    flip_prob: float = 0.03,
) -> Tuple[pd.DataFrame, List[str]]:
    """Generate activity series with a planted coordinated group.

    Args:
        n_accounts: Total number of accounts.
        group_size: Number of coordinated accounts (2 <= group_size <= n_accounts).
        n_steps: Number of time steps.
        freq: Pandas frequency of the time grid.
        seed: Seed for the random generator; the output is deterministic.
        max_group_lag: Each group member lags the shared process by 0..max_group_lag steps.
        flip_prob: Per-step probability that a group member's value is flipped.

    Returns:
        (activity, group) where activity is a boolean DataFrame with a UTC
        DatetimeIndex and one column per account (named acct_00, acct_01, ...),
        and group is the sorted list of planted account names.
    """
    if not 2 <= group_size <= n_accounts:
        raise ValueError("group_size must be between 2 and n_accounts")
    if n_steps < 10:
        raise ValueError("n_steps must be at least 10")
    rng = np.random.default_rng(seed)
    names = [f"acct_{i:02d}" for i in range(n_accounts)]
    group_idx = sorted(rng.choice(n_accounts, size=group_size, replace=False).tolist())
    group = [names[i] for i in group_idx]

    shared = _two_state_chain(rng, n_steps, p_on=0.02, p_off=0.03)
    data = {}
    for i, name in enumerate(names):
        # Account-specific background rhythm.
        p_on = rng.uniform(0.01, 0.04)
        p_off = rng.uniform(0.02, 0.05)
        own = _two_state_chain(rng, n_steps, p_on, p_off)
        if i in group_idx:
            lag = int(rng.integers(0, max_group_lag + 1))
            series = np.roll(shared, lag)
            flips = rng.random(n_steps) < flip_prob
            series = np.logical_xor(series, flips)
            # a little independent activity on top of the shared process
            extra = _two_state_chain(rng, n_steps, 0.002, 0.2)
            series = series | extra
        else:
            series = own
        data[name] = series
    index = pd.date_range("2024-01-01", periods=n_steps, freq=freq, tz="UTC")
    return pd.DataFrame(data, index=index), group
