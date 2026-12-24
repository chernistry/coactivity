"""Small synthetic checks of the onset feedback study in benchmarks/onset_feedback."""

from datetime import date, timedelta
from pathlib import Path
import sys

import numpy as np
import pytest

from coactivity.calibration.onset import OnsetFeedback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/onset_feedback"))

import feedback_batch  # noqa: E402
import onset_data  # noqa: E402
import onset_score  # noqa: E402
import upstream  # noqa: E402

YEARS = 40
SLOW = onset_score.CONSTANTS["slow"]


def rows(errors, loss=None):
    """Yearly rows of one panel. ``errors[year, method]`` is expected minus observed events."""
    loss = np.full_like(errors, 100.0) if loss is None else loss
    out = []
    for year, (error, score) in enumerate(zip(errors, loss)):
        group = dict(n=10000, events=500, expected=(500 + error).tolist(), loss=score.tolist(), square=score.tolist())
        out.append(dict(year=year, sites=10, groups=dict(onset=group, all=group)))
    return out


def test_resamples_keep_the_same_years_in_every_panel():
    w = np.vstack(list(onset_score.weights(45, 2, 300, 7)))
    assert w.shape == (300, 45) and (w.sum(1) == 45).all()
    np.testing.assert_array_equal(w, np.vstack(list(onset_score.weights(45, 2, 300, 7))))
    # A block holds consecutive years, so one block of full length holds every year once.
    assert (np.vstack(list(onset_score.weights(45, 45, 20, 7))) == 1).all()
    # Two panels whose yearly errors add to a constant: with shared years the mean never moves.
    up = np.tile(np.arange(YEARS, dtype=float)[:, None], (1, 5))
    data = {
        key: {e: onset_score.cells(rows(x), e) for e in onset_score.ENDPOINTS}
        for key, x in (("a", up), ("b", YEARS - up))
    }
    draws = onset_score.bootstrap(data, 2, 500, 1)
    np.testing.assert_allclose(draws["error"]["onset"], YEARS / 2)


def test_harm_takes_the_maximum_inside_each_resample():
    errors = np.ones((YEARS, 5))
    first, second = np.full((YEARS, 5), 100.0), np.full((YEARS, 5), 100.0)
    # The panels harm in different halves of the record.
    first[:20, onset_score.FAST] = 130.0
    second[20:, onset_score.FAST] = 130.0
    data = {
        key: {e: onset_score.cells(rows(errors, loss), e) for e in onset_score.ENDPOINTS}
        for key, loss in (("a", first), ("b", second))
    }
    draws = onset_score.bootstrap(data, 2, 2000, 3)["harm"]["loss"][:, onset_score.FAST]
    w = np.vstack(list(onset_score.weights(YEARS, 2, 2000, 3)))
    each = [100 * (w @ x[:, onset_score.FAST] / (w @ x[:, onset_score.CONSERVED]) - 1) for x in (first, second)]
    np.testing.assert_allclose(draws, np.maximum(*each))
    # A resample cannot be low in both panels, which a maximum of the panel summaries would miss.
    assert draws.min() >= 15 - 1e-9
    assert max(np.quantile(x, 0.001) for x in each) < 15


@pytest.mark.parametrize("fast_error, decision", [(10.0, "ship slow"), (30.0, "do not ship")])
def test_a_failed_step_one_blocks_step_two(fast_error, decision):
    rng = np.random.default_rng(5)
    errors = np.array([30.0, 30.0, 20.0, fast_error, 9.0]) + rng.random((YEARS, 5))
    loss = np.tile([100.0, 100.0, 100.0, 100.5, 100.2], (YEARS, 1))
    runs = {key: rows(errors, loss) for key in ("a", "b")}
    out = onset_score.decide(runs, seeds=(1, 2), reps=500)
    assert out["decision"] == decision
    assert out["step2_claimed"] == (out["step1"] == "PASS") == (decision == "ship slow")
    assert onset_score.choose("FAIL", "PASS") == "do not ship"


def history(sites, days, seed=13):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.4, (sites, days))
    p[rng.random(p.shape) < 0.05] = np.nan
    state = rng.integers(-1, 3, p.shape)
    observed = (rng.random(p.shape) < 0.9) & np.isfinite(p)
    y = np.where(observed, (rng.random(p.shape) < np.nan_to_num(p)).astype(float), np.nan)
    return p, y, observed, state


def batch(p, y, observed, state, constants=SLOW):
    second = feedback_batch.conserved(feedback_batch.pooled(p, y, observed), y, observed, state)
    return feedback_batch.onset(second, y, observed, state, *constants)


@pytest.mark.parametrize("sites, days", [(7, 250), (600, 40)])
def test_batch_equals_the_packaged_class(sites, days):
    p, y, observed, state = history(sites, days)
    live = OnsetFeedback.start(sites)
    packaged = np.empty_like(p)
    for j in range(days):
        day = date(2000, 1, 1) + timedelta(days=j)
        packaged[:, j], pending = live.issue(day, p[:, j], state[:, j])
        live = pending.advance(day, y[:, j], observed[:, j])
    expected = batch(p, y, observed, state)
    np.testing.assert_allclose(expected, packaged, rtol=0, atol=1e-12)
    other = batch(p, y, observed, state, onset_score.CONSTANTS["fast"])
    assert np.nanmax(np.abs(other - expected)) > 1e-6
    if sites == 600:
        # The daily step is capped: the gain times the information of one day exceeds one.
        starts = (state[:, 0] == 0) & observed[:, 0]
        assert (1 / SLOW[0] + 1 / SLOW[1]) * np.sum(p[starts, 0] * (1 - p[starts, 0])) > 1
        # So the shift stays inside its bound, where the cap is visible in the forecasts.
        base = feedback_batch.conserved(feedback_batch.pooled(p, y, observed), y, observed, state)
        moved = (np.abs(expected - base) / (base * (1 - base)))[:, 1:]
        assert 0 < np.nanmedian(moved[state[:, 1:] == 0]) < 0.3


def test_forecasts_do_not_use_outcomes_of_the_same_or_later_days():
    p, y, observed, state = history(9, 120)
    changed_y, changed_observed = y.copy(), observed.copy()
    changed_observed[:, 60:] = np.isfinite(p[:, 60:])
    changed_y[:, 60:] = np.where(changed_observed[:, 60:], 1.0, np.nan)
    before, after = batch(p, y, observed, state), batch(p, changed_y, changed_observed, state)
    np.testing.assert_array_equal(after[:, :61], before[:, :61])
    assert np.nanmax(np.abs(after[:, 61:] - before[:, 61:])) > 0


def test_upstream_forecasts_do_not_use_the_same_or_later_days():
    rng = np.random.default_rng(3)
    a, b = (rng.random((2, 4, 64 + 365 + 365)) < 0.35).astype(float)
    first = upstream.predict(a, b, 2002)
    day = 100
    later_a, later_b = a.copy(), b.copy()
    later_a[:, 64 + 365 + day:] = 1
    later_b[:, 64 + 365 + day:] = 1
    second = upstream.predict(later_a, later_b, 2002)
    for name in ("baseline", "candidate", "state"):
        np.testing.assert_array_equal(second[name][:, :day + 1], first[name][:, :day + 1])
    assert np.isfinite(first["candidate"]).any()
    inputs = [dict(r, a=x, b=z) for r, x, z in ((first, a, b), (second, later_a, later_b))]
    np.testing.assert_array_equal(*(upstream.basis(r)[:, :day + 1] for r in inputs))


def test_a_year_needs_enough_paired_days_in_the_year_before():
    days = np.arange(np.datetime64("1999-01-01"), np.datetime64("2002-01-01"))
    flags = np.zeros((2, 3, len(days)))
    prior = np.flatnonzero((days >= np.datetime64("2000-01-01")) & (days < np.datetime64("2001-01-01")))
    flags[0, 0, prior[onset_data.MIN_PRIOR_DAYS:]] = np.nan
    flags[0, 1, prior[onset_data.MIN_PRIOR_DAYS - 1:]] = np.nan
    # Days of the forecast year itself do not count.
    flags[1, 2, days >= np.datetime64("2001-01-01")] = np.nan
    use, block = onset_data.year_data((flags, days), 2001)
    assert use.tolist() == [0, 2]
    assert block.shape == (2, 2, 64 + 366 + 365)
