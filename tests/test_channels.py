"""Synthetic controls for the two-signal seasonal model."""

from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit

from coactivity import channels
from coactivity.channels import (
    ChannelModel,
    ChannelPlace,
    fit_channels,
    forecast_channels,
)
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
            return dict(
                covered=[] if v is None else [window], events=[window] if v else []
            )

        rows.append(dict(episode_id=f"w{i}", window=window, a=side(x), b=side(y)))
    return rows


def forecast(a, b, model, **kw):
    kw = dict(actors=("a", "b"), as_of=CUT) | kw
    return forecast_channels(episodes(a, b, kw["as_of"]), model=model, **kw)


def flat(level, name="site"):
    """A fitted intercept with a known probability."""
    return ChannelPlace(
        name, 200, 1, 200, 200, [level] + [0.0] * 4, [0.0] * 9, [0.0] * 9
    )


def model(*rows, as_of=CUT, window=DAY):
    return ChannelModel(
        "pair-all-signals-v1",
        as_of,
        window // timedelta(microseconds=1),
        "0" * 64,
        rows,
    )


def test_fit_reaches_the_minimum_of_its_penalized_likelihood():
    data = places(north=signals(1), south=signals(2, (-1.0, -2.0)))
    fitted = fit_channels(data, as_of=CUT)
    part = [np.array(p.season + p.center + p.slopes) for p in fitted.places]
    rows = []
    for a, b in (signals(1), signals(2, (-1.0, -2.0))):
        y = channels._joint(a, b)
        ok = channels._supported(channels._contexts(y))
        u = channels._inputs(channels._contexts(a), channels._contexts(b))
        season = channels._season(np.arange(SPAN) / 365.2425 + 0.0)
        rows.append((season[ok], u[ok], y[ok]))
    center = [u.mean(0) for _, u, _ in rows]
    keep = np.arange(9)
    while True:  # a shared slope below zero is removed, then the rest are fitted again
        shared = np.append(channels._SHARED, channels._RIDGE[keep])
        own = np.append(channels._PLACE, 10 * channels._RIDGE[keep])
        size = len(shared)

        def loss(flat):
            w, d = flat[:size], flat[size:].reshape(2, size)
            value = (
                np.logaddexp(0, w[0])
                - w[0] / 2
                + (shared * w**2).sum() / 2
                + (own * d**2).sum() / 2
            )
            for (s, u, a), m, e in zip(rows, center, d):
                f = np.column_stack([s, (u - m)[:, keep]]) @ (w + e)
                value += (np.logaddexp(0, f) - a * f).sum()
            return value

        found = minimize(
            loss,
            np.zeros(3 * size),
            method="L-BFGS-B",
            options=dict(maxiter=9000, ftol=1e-15, gtol=1e-9),
        )
        w, d = found.x[:size], found.x[size:].reshape(2, size)
        if (w[5:] >= 0).all():
            break
        keep = keep[w[5:] >= 0]
    assert 0 < len(keep) < 9  # the example exercises both cases
    for p, m, e in zip(part, center, d):
        slopes = np.zeros(9)
        slopes[keep] = np.maximum((w + e)[5:], 0)
        np.testing.assert_allclose(p[:5], (w + e)[:5], atol=2e-3)
        np.testing.assert_allclose(p[5:14], m, atol=1e-6)
        np.testing.assert_allclose(p[14:], slopes, atol=2e-3)


def test_forecast_matches_an_intercept_and_counts_joint_events():
    a, b = [0] * 60 + [1, 0, 1, 1], [0] * 63 + [1]
    result = forecast(a, b, model(flat(-2.5)))
    assert result.probability == pytest.approx(expit(-2.5), abs=1e-12)
    assert result.positives == 1
    assert result.reference_rate == 1.5 / 65
    assert result.reason is None


def test_forecast_reads_only_the_supplied_windows():
    fitted = fit_channels(places(site=signals(3)), as_of=CUT)
    a, b = signals(4)
    first = forecast(a, b, fitted)
    assert (
        forecast(
            np.append(1 - a[:-64], a[-64:]), np.append(1 - b[:-64], b[-64:]), fitted
        )
        == first
    )
    assert forecast(a, b, fitted, place="site") == first
    assert first.snapshot.operation == "forecast_channels"
    other = fit_channels(places(site=signals(5)), as_of=CUT)
    assert forecast(a, b, other).model_sha256 != first.model_sha256
    assert 0 < first.probability < 1
    # Compare coordinate-wise ordered features. Four recent events alone
    # need not outrank a long active history with a different run length.
    busy = forecast([0] * 60 + [1] * 4, [0] * 60 + [1] * 4, fitted).probability
    quiet = forecast([0] * 64, [0] * 64, fitted).probability
    full = forecast([1] * 64, [1] * 64, fitted).probability
    assert full > first.probability > quiet > 0
    assert full > busy > quiet


def test_missing_history_abstains_as_for_every_method():
    fitted = model(flat(-1))
    a = [None] * 33 + [0] * 31
    assert forecast(a, [1] * 64, fitted).reason == "insufficient_observation"
    assert forecast([0] * 56 + [None] * 8, [1] * 64, fitted).reason == "stale_history"
    # A known absence of one signal resolves a window even if the other is missing.
    known = forecast([None] * 33 + [0] * 31, [0] * 64, fitted)
    assert known.reason is None and known.observed == 64


def test_cutoffs_places_and_windows_are_checked():
    a, b = signals(3)
    fitted = model(flat(-1), flat(-2, "other"))
    for change, message in (
        (dict(as_of=CUT - DAY), "future_channel_model"),
        (dict(as_of=CUT + 367 * DAY), "stale_channel_model"),
        (dict(as_of=CUT + DAY / 2), "channel_grid_mismatch"),
        ({}, "unknown_channel_place"),
        (dict(place="elsewhere"), "unknown_channel_place"),
    ):
        with pytest.raises(ContractError, match=message):
            forecast(a, b, fitted, **change)
    assert forecast(a, b, fitted, place="other", as_of=CUT + 366 * DAY).reason is None
    with pytest.raises(ContractError, match="forecast_window_mismatch"):
        forecast_channels(
            episodes(a, b, step=timedelta(hours=1)),
            actors=("a", "b"),
            as_of=CUT,
            model=fitted,
            place="site",
        )
    with pytest.raises(ContractError, match="expected_channel_model"):
        forecast(a, b, fitted.to_dict(), place="site")


def test_a_place_without_events_borrows_from_its_group():
    quiet = signals(6, (-2.5, -4.0))
    quiet = (quiet[0], np.zeros(SPAN))
    alone = fit_channels(places(quiet=quiet), as_of=CUT)
    grouped = fit_channels(places(quiet=quiet, busy=signals(7)), as_of=CUT)
    assert (
        alone.places[0].joint
        == next(p for p in grouped.places if p.name == "quiet").joint
        == 0
    )
    assert alone.places[0].observed_b == SPAN - 64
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
    two = fit_channels(
        {"site": dict(start="2000-01-01T00:00:00Z", a=lists[0], b=lists[1])}, as_of=CUT
    )
    assert one == two
    assert (
        one.history_sha256
        != fit_channels(places(site=(a, b)), as_of=CUT).history_sha256
    )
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
        (
            dict(histories={"x": dict(start=CUT - 9 * DAY, a=[0] * 3, b=[0] * 4)}),
            "unaligned_channel_history",
        ),
        (
            dict(
                histories={"x": dict(start=CUT - 243 * DAY, a=[0] * 243, b=[0] * 243)}
            ),
            "insufficient_channel_history",
        ),
        (
            dict(histories={"x": dict(start=CUT - 3 * DAY, a=[0, 1, 2], b=[0] * 3)}),
            "invalid_channel_values",
        ),
        (
            dict(histories={"x": dict(start=CUT - 3 * DAY, a=["0"] * 3, b=[0] * 3)}),
            "invalid_channel_values",
        ),
        (
            dict(
                histories={
                    "x": dict(start=CUT - 3 * DAY, a=np.ma.masked_all(3), b=[0] * 3)
                }
            ),
            "invalid_channel_values",
        ),
        (
            dict(histories={"x": dict(start=CUT - 3 * DAY, a=[[0]] * 3, b=[0] * 3)}),
            "invalid_channel_values",
        ),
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
    good = model(flat(-1)).to_dict()
    assert ChannelModel(**good) == model(flat(-1))
    with pytest.raises(ContractError):
        ChannelModel(**(good | change))


@pytest.mark.parametrize("value", [float("nan"), 1001.0, "1", True])
def test_bad_model_numbers(value):
    good = model(flat(-1)).to_dict()
    good["places"][0]["center"][3] = value
    with pytest.raises(ContractError):
        ChannelModel(**good)
    slopes = model(flat(-1)).to_dict()
    slopes["places"][0]["slopes"][-1] = -0.1
    with pytest.raises(ContractError):
        ChannelModel(**slopes)
    double = model(flat(-1)).to_dict()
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
    args = ["forecast", str(past), "--method", "all_signals", "--model", str(saved)]
    assert main([*args, "--place", "other"]) == 0
    expected = forecast_channels(**payload, model=fitted, place="other")
    assert json.loads(capsys.readouterr().out) == expected.to_dict()
    for bad in (
        args,  # two places and no choice
        args[:4],  # no model
        [*args[:2], "--model", str(saved)],  # a model for another method
        [*args[:2], "--place", "other"],
        ["forecast", str(past), "--method", "all_signals", "--model", "-"],
    ):
        assert main(bad) == 2
        assert json.loads(capsys.readouterr().err)["error"]
    for text in ("{}", "[]", '{"format":"pair-all-signals-v1"}', "{"):
        saved.write_text(text)
        assert main([*args, "--place", "other"]) == 2


def test_mapping_order_has_no_effect_and_empty_signals_are_visible():
    data = places(west=signals(14), east=signals(15))
    fitted = fit_channels(data, as_of=CUT)
    assert fitted == fit_channels(dict(reversed(list(data.items()))), as_of=CUT)
    zeros = np.zeros(SPAN)
    flat_place = fit_channels(places(dry=(zeros, zeros)), as_of=CUT).places[0]
    assert flat_place.observed_a == flat_place.observed_b == SPAN - 64
    with pytest.raises(ContractError, match="unobserved_channel"):
        fit_channels(places(dry=(zeros, np.full(SPAN, np.nan))), as_of=CUT)
    with pytest.raises(ContractError, match="unknown_channel_place"):
        forecast(zeros, zeros, fitted, place=[])
    with pytest.raises(ContractError, match="channel_history_cutoff"):
        fit_channels(data, as_of=CUT + DAY)
    with pytest.raises(ContractError, match="invalid_channel_support"):
        ChannelPlace(**(flat_place.to_dict() | dict(observed_a=0)))


def test_submicrosecond_width_cannot_round_trip_as_a_different_grid():
    import pandas as pd

    span = pd.Timedelta(nanoseconds=1500)
    start = pd.Timestamp(CUT) - 244 * span
    records = {"x": dict(start=start, a=[0] * 244, b=[0] * 244)}
    with pytest.raises(ContractError, match="invalid_channel_window"):
        fit_channels(records, as_of=CUT, window=span)


def test_loader_checks_group_limit_including_initial_context():
    slots = channels._LIMIT // 2 - 64
    doc = model(flat(-1, "one"), flat(-1, "two")).to_dict()
    for p in doc["places"]:
        p.update(windows=slots, observed_a=slots, observed_b=slots)
    assert ChannelModel(**doc).to_dict() == doc
    doc["places"][1]["windows"] += 1
    doc["places"][1]["observed_a"] += 1
    doc["places"][1]["observed_b"] += 1
    with pytest.raises(ContractError, match="channel_history_limit"):
        ChannelModel(**doc)
