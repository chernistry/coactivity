"""Check the public streaming contract against analytical one-step forecasts."""

from datetime import date, datetime, timedelta
import json
import math
import numpy as np
import pytest

from coactivity.calibration import OnsetFeedback

DAY = date(2024, 2, 28)
NEXT = DAY + timedelta(days=1)


def test_residual_is_charged_only_after_close():
    start = OnsetFeedback.start(3)
    p = np.array([0.2, 0.2, 0.5])
    values, pending = start.issue(DAY, p, [0, 1, -1])
    np.testing.assert_equal(values, p)
    values[:] = 1
    p[:] = 0
    np.testing.assert_equal(pending.forecast(DAY), [0.2, 0.2, 0.5])
    after = pending.advance(DAY, [1, 0, 0], [True] * 3)
    # The total residual is 0.1, the onset residual is 0.8.
    delta = 0.625 * 0.1 + 0.375 * 0.8
    assert after.integral == pytest.approx(delta / 80)
    assert after.recent == pytest.approx(delta / 10)
    state = [0, 3, -1]
    before = after.prior.issue(NEXT, [0.2, 0.2, 0.5], state)[0]
    q, open_day = after.issue(NEXT, [0.2, 0.2, 0.5], state)
    assert q[0] == pytest.approx(
        before[0] + delta * (1 / 80 + 1 / 10) * before[0] * (1 - before[0])
    )
    assert before[1:].tobytes() == q[1:].tobytes()
    assert after.last == DAY
    np.testing.assert_equal(open_day.forecast(NEXT), q)


def test_restart_and_explicit_gap():
    a = OnsetFeedback.start(4)
    for j in range(34):
        day = DAY + timedelta(days=j)
        q, pending = a.issue(day, [0.15, 0.0, 1.0, np.nan], [0, 0, 0, -1])
        np.testing.assert_equal(q[1:], [0.0, 1.0, np.nan])
        copy = OnsetFeedback.loads(pending.dumps())
        np.testing.assert_equal(copy.forecast(day), q)
        if j == 12:
            b = copy.advance(day, [np.nan] * 4, [False] * 4)
            assert b.recent == pytest.approx(a.recent * math.exp(-1 / 30))
            assert b.integral == a.integral
        else:
            b = copy.advance(day, [float(j % 2), 0, 1, np.nan], [True] * 3 + [False])
        assert OnsetFeedback.loads(b.dumps()) == b
        a = b


def test_cannot_skip_or_overwrite_a_day():
    start = OnsetFeedback.start(1)
    for day in [datetime(2020, 1, 1), None]:
        with pytest.raises(ValueError):
            start.issue(day, [0.4], [0])
    with pytest.raises(ValueError):
        start.advance(DAY, [0], [True])
    first = start.issue(DAY, [0.3], [0])[1]
    with pytest.raises(ValueError):
        first.issue(NEXT, [0.4], [0])
    with pytest.raises(ValueError):
        first.advance(NEXT, [1], [True])
    a = first.advance(DAY, [1], [True])
    for day in [DAY, NEXT + timedelta(days=1)]:
        with pytest.raises(ValueError):
            a.issue(day, [0.2], [0])


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "unknown"),
        ("extra", 1),
        ("integral", True),
        ("recent", 0.25),
        ("prior", None),
        ("integral", float("nan")),
    ],
)
def test_invalid_restore(field, value):
    saved = json.loads(OnsetFeedback.start(1).dumps())
    with pytest.raises(ValueError):
        OnsetFeedback.loads(json.dumps({**saved, field: value}))


@pytest.mark.parametrize(
    "p,state",
    [
        ([-0.1], [0]),
        ([np.inf], [1]),
        ([0.4], [-2]),
        ([0.4], [0.1]),
        ([0.4], [0, 1]),
        (np.ma.array([0.4]), [0]),
    ],
)
def test_invalid_input(p, state):
    with pytest.raises(ValueError):
        OnsetFeedback.start(1).issue(DAY, p, state)


def test_invalid_outcomes():
    pending = OnsetFeedback.start(1).issue(DAY, [0.1], [0])[1]
    for y, seen in [
        ([np.nan], [True]),
        ([0.9], [False]),
        ([1], [1]),
        ([1, 1], [True]),
        ([0], np.ma.array([True])),
    ]:
        with pytest.raises(ValueError):
            pending.advance(DAY, y, seen)


def test_respect_numpy_error_settings():
    with np.errstate(all="raise"):
        state = OnsetFeedback.start(2)
        pending = state.issue(DAY, [0.2, 0.3], [0, 1])[1]
        state = pending.advance(DAY, [1.0, 0.0], [True, True])
        forecast, _ = state.issue(NEXT, [0.2, 0.3], [0, 1])
        assert np.all(np.isfinite(forecast))
