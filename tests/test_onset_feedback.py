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
    assert after.integral == pytest.approx(delta / 160)
    assert after.recent == pytest.approx(delta / 20)
    state = [0, 3, -1]
    before = after.prior.issue(NEXT, [0.2, 0.2, 0.5], state)[0]
    q, open_day = after.issue(NEXT, [0.2, 0.2, 0.5], state)
    assert q[0] == pytest.approx(
        before[0] + delta * (1 / 160 + 1 / 20) * before[0] * (1 - before[0])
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
            assert b.recent == pytest.approx(a.recent * math.exp(-1 / 60))
            assert b.integral == a.integral
        else:
            b = copy.advance(day, [float(j % 2), 0, 1, np.nan], [True] * 3 + [False])
        assert OnsetFeedback.loads(b.dumps()) == b
        a = b


def stream(p, y, observed, state, reload_every=None):
    current = OnsetFeedback.start(p.shape[0])
    issued, before = np.empty_like(p), np.empty_like(p)
    for j in range(p.shape[1]):
        day = DAY + timedelta(days=j)
        issued[:, j], pending = current.issue(day, p[:, j], state[:, j])
        if reload_every and j % reload_every == 0:
            pending = OnsetFeedback.loads(pending.dumps())
        before[:, j] = pending.prior.forecast(day)
        current = pending.advance(day, y[:, j], observed[:, j])
    return issued, before, current


def test_later_outcomes_do_not_change_issued_forecasts():
    rng = np.random.default_rng(13)
    p = rng.uniform(0, 0.3, (8, 120))
    p[rng.random(p.shape) < 0.05] = np.nan
    state = rng.integers(-1, 3, p.shape)
    observed = (rng.random(p.shape) < 0.9) & np.isfinite(p)
    y = np.where(observed, (rng.random(p.shape) < np.nan_to_num(p)).astype(float), np.nan)
    issued, before, last = stream(p, y, observed, state)
    again, _, restarted = stream(p, y, observed, state, reload_every=7)
    np.testing.assert_equal(again, issued)
    assert restarted == last
    changed = y.copy()
    changed[:, 60:] = np.where(observed[:, 60:], 1.0, np.nan)
    other = stream(p, changed, observed, state)[0]
    np.testing.assert_equal(other[:, :61], issued[:, :61])
    assert np.nanmax(np.abs(other[:, 61:] - issued[:, 61:])) > 0
    # Only starts are changed. Repeats and unknown states keep the earlier forecast.
    assert issued[state != 0].tobytes() == before[state != 0].tobytes()


def test_a_wide_panel_caps_the_daily_step():
    p = np.full(600, 0.5)
    pending = OnsetFeedback.start(600).issue(DAY, p, np.zeros(600, int))[1]
    after = pending.advance(DAY, np.ones(600), np.ones(600, bool))
    # Uncapped, the sum of residuals, 300, would be divided by 160 and by 20.
    step = 300 / ((1 / 160 + 1 / 20) * 600 * 0.25)
    assert after.integral == pytest.approx(step / 160)
    assert after.recent == pytest.approx(step / 20)


@pytest.mark.parametrize("outcome,sign", [(1.0, 1), (0.0, -1)])
def test_the_earlier_stages_stop_at_their_limits(outcome, sign):
    pending = OnsetFeedback.start(1200).issue(DAY, np.full(1200, 0.5), np.repeat([0, 1], 600))[1]
    after = pending.advance(DAY, np.full(1200, outcome), np.ones(1200, bool)).prior
    # Without limits this day would give offsets of about 1.5 and 1.7.
    assert after.pool.offset == pytest.approx(sign * math.log(1.5))
    assert after.contrast == pytest.approx(sign / 3)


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
