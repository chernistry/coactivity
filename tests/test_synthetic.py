"""Tests for coactivity.synthetic."""
from __future__ import annotations

import pandas as pd
import pytest

from coactivity.synthetic import generate_activity


def test_shape_and_group() -> None:
    df, group = generate_activity(n_accounts=10, group_size=3, n_steps=500, seed=1)
    assert df.shape == (500, 10)
    assert len(group) == 3 and set(group) <= set(df.columns)
    assert df.dtypes.eq(bool).all()
    assert isinstance(df.index, pd.DatetimeIndex)


def test_deterministic_for_seed() -> None:
    a, ga = generate_activity(seed=5)
    b, gb = generate_activity(seed=5)
    c, _ = generate_activity(seed=6)
    assert ga == gb and a.equals(b)
    assert not a.equals(c)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        generate_activity(n_accounts=5, group_size=1)
    with pytest.raises(ValueError):
        generate_activity(n_accounts=5, group_size=6)


def test_planted_pair_example_pvalue() -> None:
    from examples.synthetic import planted_pair_pvalue

    assert planted_pair_pvalue() == pytest.approx(0.02)
