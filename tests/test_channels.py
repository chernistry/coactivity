"""Synthetic controls for the two-signal seasonal model."""

from datetime import datetime, timedelta, timezone
import json
import math

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit

from coactivity import channels
from coactivity.channels import ChannelModel, ChannelPlace, fit_channels, forecast_channels
from coactivity.schema import ContractError

DAY = timedelta(days=1)
CUT = datetime(2003, 1, 1, tzinfo=timezone.utc)
SPAN = 1096  # days of 2000-2002


def signals(seed, level=(-1.5, -2.5), swing=1.5, days=SPAN):
    """Two persistent daily signals with a common annual season."""
    rng = np.random.default_rng(seed)
    wave = swing * np.cos(2 * np.pi * np.arange(days) / 365.2425)
    a, b = np.zeros(days), np.zeros(days)
    for t in range(days):
        past = (a[t - 1], b[t - 1]) if t else (0, 0)
        a[t] = rng.random() < expit(level[0] + wave[t] + 1.5 * past[0])
        b[t] = rng.random() < expit(level[1] + wave[t] + 1.5 * past[1] + a[t])
    return a, b


def places(**series):
    return {k: dict(start=CUT - SPAN * DAY, a=a, b=b) for k, (a, b) in series.items()}


def episodes(a, b, stop=CUT, step=DAY):
    """The last 64 windows before stop. None means a window without coverage."""
    rows = []
    for i, (x, y) in enumerate(zip(a[-64:], b[-64:])):
        window = [stop - (64 - i) * step, stop - (63 - i) * step]

        def side(v):
            return dict(covered=[] if v is None else [window], events=[window] if v else [])

        rows.append(dict(episode_id=f"w{i}", window=window, a=side(x), b=side(y)))
    return rows


def forecast(a, b, model, **kw):
    kw = dict(actors=("a", "b"), as_of=CUT) | kw
    return forecast_channels(episodes(a, b, kw["as_of"]), model=model, **kw)


def flat(level, name="site"):
    """A place whose parts only hold an intercept, so forecasts are known exactly."""
    parts = [[v] + [0.0] * (channels._TERMS + 2 * channels._INPUTS - 1) for v in level]
    return ChannelPlace(name, 200, 1, parts, (200, 10, 200, 12))


def model(*rows, as_of=CUT, window=DAY):
    return ChannelModel("pair-channels-v1", as_of, window // timedelta(microseconds=1), "0" * 64, rows)


def test_fit_reaches_the_minimum_of_its_penalized_likelihood():
    data = places(north=signals(1), south=signals(2, (-1.0, -2.0)))
    fitted = fit_channels(data, as_of=CUT)
    part = [np.array(p.parts[0]) for p in fitted.places]
    rows = []
    for (a, b), place in zip((signals(1), signals(2, (-1.0, -2.0))), fitted.places):
        y = channels._joint(a, b)
        ok = channels._supported(channels._contexts(y))
        u = np.column_stack([channels._signals(channels._contexts(a)), channels._signals(channels._contexts(b))[:, 1]])
        season = channels._season(np.arange(SPAN) / 365.2425 + 0.0)
        rows.append((season[ok], u[ok], a[ok]))
    center = [u.mean(0) for _, u, _ in rows]
    keep = np.arange(4)
    while True:  # a shared slope below zero is removed, then the rest are fitted again
        shared = np.append(channels._SHARED, channels._RIDGE[keep])
        own = np.append(channels._PLACE, 10 * channels._RIDGE[keep])
        size = len(shared)

        def loss(flat):
            w, d = flat[:size], flat[size:].reshape(2, size)
            value = np.logaddexp(0, w[0]) - w[0] / 2 + (shared * w**2).sum() / 2 + (own * d**2).sum() / 2
            for (s, u, a), m, e in zip(rows, center, d):
                f = np.column_stack([s, (u - m)[:, keep]]) @ (w + e)
                value += (np.logaddexp(0, f) - a * f).sum()
            return value

        found = minimize(loss, np.zeros(3 * size), method="L-BFGS-B", options=dict(maxiter=9000, ftol=1e-15, gtol=1e-9))
        w, d = found.x[:size], found.x[size:].reshape(2, size)
        if (w[5:] >= 0).all():
            break
        keep = keep[w[5:] >= 0]
    assert 0 < len(keep) < 4  # the example exercises both cases
    for p, m, e in zip(part, center, d):
        slopes = np.zeros(4)
        slopes[keep] = np.maximum((w + e)[5:], 0)
        np.testing.assert_allclose(p[:5], (w + e)[:5], atol=2e-3)
        np.testing.assert_allclose(p[5:9], m, atol=1e-6)
        np.testing.assert_allclose(p[9:], slopes, atol=2e-3)


def test_forecast_combines_both_orders_in_log_odds():
    a, b = [0] * 60 + [1, 0, 1, 1], [0] * 63 + [1]
    levels = (-1.0, 0.5, -2.0, 1.0)
    p, q, r, s = expit(levels)
    odds = [math.log(x / (1 - x)) for x in (p * q, r * s)]
    result = forecast(a, b, model(flat(levels)))
    assert result.probability == pytest.approx(expit(sum(odds) / 2), abs=1e-12)
    assert result.positives == 1
    assert result.reference_rate == 1.5 / 65
    assert result.reason is None


def test_forecast_reads_only_the_supplied_windows():
    fitted = fit_channels(places(site=signals(3)), as_of=CUT)
    a, b = signals(4)
    first = forecast(a, b, fitted)
    assert forecast(np.append(1 - a[:-64], a[-64:]), np.append(1 - b[:-64], b[-64:]), fitted) == first
    assert forecast(a, b, fitted, place="site") == first
    assert first.snapshot.operation == "forecast_channels"
    other = fit_channels(places(site=signals(5)), as_of=CUT)
    assert forecast(a, b, other).model_sha256 != first.model_sha256
    assert 0 < first.probability < 1
    # Recent joint events raise the forecast, since no slope is negative.
    busy = forecast([0] * 60 + [1] * 4, [0] * 60 + [1] * 4, fitted).probability
    quiet = forecast([0] * 64, [0] * 64, fitted).probability
    assert busy > first.probability > quiet > 0


def test_missing_history_abstains_as_for_every_method():
    fitted = model(flat((-1, 0, -1, 0)))
    a = [None] * 33 + [0] * 31
    assert forecast(a, [1] * 64, fitted).reason == "insufficient_observation"
    assert forecast([0] * 56 + [None] * 8, [1] * 64, fitted).reason == "stale_history"
    # A known absence of one signal resolves a window even if the other is missing.
    known = forecast([None] * 33 + [0] * 31, [0] * 64, fitted)
    assert known.reason is None and known.observed == 64


def test_cutoffs_places_and_windows_are_checked():
    a, b = signals(3)
    fitted = model(flat((-1, 0, -1, 0)), flat((-2, 0, -2, 0), "other"))
    for change, message in (
        (dict(as_of=CUT - DAY), "future_channel_model"),
        (dict(as_of=CUT + 367 * DAY), "stale_channel_model"),
        ({}, "unknown_channel_place"),
        (dict(place="elsewhere"), "unknown_channel_place"),
    ):
        with pytest.raises(ContractError, match=message):
            forecast(a, b, fitted, **change)
    assert forecast(a, b, fitted, place="other", as_of=CUT + 366 * DAY).reason is None
    with pytest.raises(ContractError, match="forecast_window_mismatch"):
        forecast_channels(
            episodes(a, b, step=timedelta(hours=1)), actors=("a", "b"), as_of=CUT, model=fitted, place="site"
        )
    with pytest.raises(ContractError, match="expected_channel_model"):
        forecast(a, b, fitted.to_dict(), place="site")


def test_a_place_without_events_borrows_from_its_group():
    quiet = signals(6, (-2.5, -4.0))
    quiet = (quiet[0], np.zeros(SPAN))
    alone = fit_channels(places(quiet=quiet), as_of=CUT)
    grouped = fit_channels(places(quiet=quiet, busy=signals(7)), as_of=CUT)
    assert alone.places[0].joint == next(p for p in grouped.places if p.name == "quiet").joint == 0
    assert alone.places[0].factor_rows[3] == 0
    a, b = [0] * 64, [0] * 64
    one = forecast(a, b, alone).probability
    many = forecast(a, b, grouped, place="quiet").probability
    assert 0 < one < many < forecast(a, b, grouped, place="busy").probability


def test_fit_accepts_unknown_values_and_records_its_input():
    a, b = signals(8)
    hidden = b.copy()
    hidden[::7] = np.nan
    lists = [[None if np.isnan(v) else int(v) for v in x] for x in (a, hidden)]
    one = fit_channels(places(site=(a, hidden)), as_of=CUT)
    two = fit_channels({"site": dict(start="2000-01-01T00:00:00Z", a=lists[0], b=lists[1])}, as_of=CUT)
    assert one == two
    assert one.history_sha256 != fit_channels(places(site=(a, b)), as_of=CUT).history_sha256
    known = int(np.isfinite(channels._joint(a, hidden)[64:]).sum())
    assert one.places[0].windows == known < SPAN - 64
    assert ChannelModel(**json.loads(json.dumps(one.to_dict()))) == one


@pytest.mark.parametrize(
    "change,message",
    [
        (dict(as_of=CUT - DAY), "future_channel_history"),
        (dict(window=timedelta(0)), "invalid_channel_window"),
        (dict(window=1), "invalid_channel_window"),
        (dict(histories={}), "expected_channel_histories"),
        (dict(histories={"": dict(start=CUT, a=[0], b=[0])}), "."),
        (dict(histories={"x": dict(start=CUT, a=[0])}), "invalid_channel_history"),
        (dict(histories={"x": dict(start=CUT - 9 * DAY, a=[0] * 3, b=[0] * 4)}), "unaligned_channel_history"),
        (dict(histories={"x": dict(start=CUT - 243 * DAY, a=[0] * 243, b=[0] * 243)}), "insufficient_channel_history"),
        (dict(histories={"x": dict(start=CUT - 3 * DAY, a=[0, 1, 2], b=[0] * 3)}), "invalid_channel_values"),
        (dict(histories={"x": dict(start=CUT - 3 * DAY, a=["0"] * 3, b=[0] * 3)}), "invalid_channel_values"),
        (dict(histories={"x": dict(start=CUT - 3 * DAY, a=np.ma.masked_all(3), b=[0] * 3)}), "invalid_channel_values"),
        (dict(histories={"x": dict(start=CUT - 3 * DAY, a=[[0]] * 3, b=[0] * 3)}), "invalid_channel_values"),
    ],
)
def test_bad_histories(change, message):
    kw = dict(histories=places(site=signals(9)), as_of=CUT) | change
    with pytest.raises(ContractError, match=message):
        fit_channels(kw.pop("histories"), **kw)


@pytest.mark.parametrize(
    "change",
    [
        dict(format="pair-channels-v0"),
        dict(as_of=5),
        dict(window_us=0),
        dict(window_us=10**90),
        dict(window_us=True),
        dict(history_sha256="A" * 64),
        dict(places=[]),
        dict(places=["site"]),
        dict(places=[dict(name="site")]),
    ],
)
def test_bad_model_documents(change):
    good = model(flat((-1, 0, -1, 0))).to_dict()
    assert ChannelModel(**good) == model(flat((-1, 0, -1, 0)))
    with pytest.raises(ContractError):
        ChannelModel(**(good | change))


@pytest.mark.parametrize("value", [float("nan"), 1001.0, "1", True])
def test_bad_model_numbers(value):
    good = model(flat((-1, 0, -1, 0))).to_dict()
    good["places"][0]["parts"][2][3] = value
    with pytest.raises(ContractError):
        ChannelModel(**good)
    slopes = model(flat((-1, 0, -1, 0))).to_dict()
    slopes["places"][0]["parts"][0][-1] = -0.1
    with pytest.raises(ContractError):
        ChannelModel(**slopes)
    double = model(flat((-1, 0, -1, 0))).to_dict()
    double["places"] *= 2
    with pytest.raises(ContractError, match="duplicate_channel_place"):
        ChannelModel(**double)


def test_channel_cli(tmp_path, capsys):
    from coactivity.cli import main

    a, b = signals(10)
    fitted = fit_channels(places(site=signals(11), other=signals(12)), as_of=CUT)
    payload = dict(actors=["a", "b"], episodes=episodes(a, b), as_of=CUT)
    past, saved = tmp_path / "past.json", tmp_path / "model.json"
    past.write_text(json.dumps(payload, default=lambda d: d.isoformat()))
    saved.write_text(json.dumps(fitted.to_dict()))
    args = ["forecast", str(past), "--method", "channels", "--model", str(saved)]
    assert main([*args, "--place", "other"]) == 0
    expected = forecast_channels(**payload, model=fitted, place="other")
    assert json.loads(capsys.readouterr().out) == expected.to_dict()
    for bad in (
        args,  # two places and no choice
        args[:4],  # no model
        [*args[:2], "--model", str(saved)],  # a model for another method
        [*args[:2], "--place", "other"],
        ["forecast", str(past), "--method", "channels", "--model", "-"],
    ):
        assert main(bad) == 2
        assert json.loads(capsys.readouterr().err)["error"]
    for text in ("{}", "[]", '{"format":"pair-channels-v1"}', "{"):
        saved.write_text(text)
        assert main([*args, "--place", "other"]) == 2
