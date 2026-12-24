"""Pre-cut counts, exact fallbacks and a data-only continuation model."""

from datetime import datetime, timedelta, timezone
import json

import numpy as np
import pytest
from scipy.optimize import minimize

from coactivity.channels import forecast_channels
from coactivity.continuation import (
    ContinuationModel,
    Transitions,
    _adjust,
    _simple_rates,
    fit_continuation,
    forecast_continuation,
)
from coactivity.provenance import content_hash
from coactivity.schema import ContractError

CUT = datetime(2021, 1, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def history(hits=()):
    x = [int(j in hits) for j in range(-64, 366)]
    return dict(start=CUT - 430 * DAY, a=x, b=x.copy())


@pytest.fixture(scope="module")
def model():
    return fit_continuation(
        {"dry": history(), "a": history(range(20)), "b": history(range(20))}, as_of=CUT
    )


def payload(last=1, as_of=CUT + DAY, fill=0):
    episodes = []
    for j in range(64):
        window = [as_of - (64 - j) * DAY, as_of - (63 - j) * DAY]
        x = last if j == 63 else fill
        side = dict(
            covered=[] if x is None else [window], events=[window] if x == 1 else []
        )
        episodes.append(dict(episode_id=f"d{j}", window=window, a=side, b=side))
    return dict(episodes=episodes, actors=["a", "b"], as_of=as_of)


def test_zero_year_and_peer_counts(model):
    a, b, dry = model.counts
    assert dry.days[1] == 29 and sum(dry.days) == 366
    assert sum(dry.hits) == 0 and dry.opportunities == 0
    assert (a.opportunities, a.repeats, b.opportunities, b.repeats) == (20, 19, 20, 19)
    loaded = ContinuationModel(
        **json.loads(json.dumps(model.to_dict(), allow_nan=False))
    )
    assert loaded == model
    result = forecast_continuation(**payload(), model=loaded, place="dry")
    assert result.probability == pytest.approx(38.5 / 41)
    assert (
        result.to_dict()
        == forecast_continuation(**payload(), model=model, place="dry").to_dict()
    )


def test_lag_context_and_missing_target():
    row = history([-1, 0, 1, 4])
    row["a"][65] = None  # unresolved joint target following a confirmed event
    row["a"][66] = None  # a known absence on the other side resolves this day
    fit = fit_continuation({"x": row}, as_of=CUT)
    c = fit.counts[0]
    assert (c.days[0], c.hits[0], c.opportunities, c.repeats) == (30, 2, 2, 1)
    assert (
        forecast_continuation(**payload(), model=fit).probability
        == forecast_channels(**payload(), model=fit.base).probability
    )


def test_other_places_only_and_thresholds():
    def record(name, n, k, exposure=14, events=0):
        return Transitions(name, [exposure] + [30] * 11, [events, k] + [0] * 10, n, k)

    site = record("x", 10, 9)
    a, b = record("a", 20, 10), record("b", 20, 10)
    p = np.array([0.17, 0.26, 0.31])
    last = np.array([1, 0, np.nan])
    got = _adjust((site, a, b), 0, 1, last, p)
    assert got[0] == pytest.approx((9 + 32 * 0.5) / 42)
    np.testing.assert_array_equal(got[1:], p[1:])
    for counts in (
        (site, record("a", 25, 20)),
        (site, a, record("b", 19, 15)),
        (site, a, record("b", 20, 6)),
        (record("x", 10, 9, exposure=13), a, b),
        (record("x", 10, 9, events=1), a, b),
        (record("x", 30, 30), record("a", 30, 30), record("b", 30, 30)),
    ):
        np.testing.assert_array_equal(_adjust(counts, 0, 1, last, p), p)


def repeats(name, n, k):
    """A place with n days after an event, k of them with another event."""
    return Transitions(name, [31] * 12, [min(31, max(0, k - 31 * m)) for m in range(12)], n, k)


def test_simple_rates_maximize_the_stated_posterior():
    rng = np.random.default_rng(2)
    n = np.array([0, 1, 5, 12, 40, 300])
    k = rng.binomial(n, [0.5, 0.9, 0.2, 0.8, 0.6, 0.3])
    rows = [repeats(f"p{i}", int(a), int(b)) for i, (a, b) in enumerate(zip(n, k))]

    def loss(w):
        level, shift = w[0], w[1:]
        half = (np.logaddexp(0, level) + np.logaddexp(0, -level)) / 2  # one day, half of it a repeat
        return (n * np.logaddexp(0, level + shift) - k * (level + shift)).sum() + half + (shift**2).sum() / 2

    w = minimize(loss, np.zeros(7), method="BFGS", options=dict(gtol=1e-9)).x
    got = _simple_rates(rows)
    np.testing.assert_allclose(list(got.values()), 1 / (1 + np.exp(-w[0] - w[1:])), rtol=1e-5)
    assert got == _simple_rates(rows[::-1])
    assert _simple_rates([repeats("x", 0, 0)]) == {"x": 0.5}
    for hits in (0, 366):  # a year without repeats and a year of nothing else
        rate = _simple_rates([repeats(f"p{i}", 366, hits) for i in range(300)])["p0"]
        assert 0 < rate < 1 and rate == pytest.approx(hits / 366, abs=1e-4)
    # Rounding in the sums of a large group stays above a fixed step size of 1e-10.
    assert min(_simple_rates([repeats(f"p{i}", 366, 366) for i in range(3000)]).values()) > 0.999


def test_simple_rule_needs_no_peers_and_keeps_other_days(model):
    rates = _simple_rates(model.counts)
    assert rates["dry"] < rates["a"] == pytest.approx(rates["b"])
    result = forecast_continuation(**payload(), model=model, place="dry", rule="simple")
    assert result.probability == rates["dry"]
    reordered = json.loads(json.dumps(model.to_dict()))
    reordered["counts"].reverse()
    reordered["base"]["places"].reverse()
    loaded = ContinuationModel(**reordered)
    assert forecast_continuation(**payload(), model=loaded, place="dry", rule="simple").probability == rates["dry"]
    alone = fit_continuation({"a": history(range(20))}, as_of=CUT)
    march = payload(as_of=CUT + 70 * DAY)
    for doc, acts in ((march, True), (payload(), False)):  # March had no event last year, January had
        direct = forecast_channels(**doc, model=alone.base).probability
        assert forecast_continuation(**doc, model=alone).probability == direct
        got = forecast_continuation(**doc, model=alone, rule="simple").probability
        assert got == (_simple_rates(alone.counts)["a"] if acts else direct) and (got != direct) == acts


def test_receipts_name_the_rule_and_keep_those_of_the_default(model):
    default = forecast_continuation(**payload(), model=model, place="dry")
    assert default.to_dict() == forecast_continuation(**payload(), model=model, place="dry", rule="peers").to_dict()
    old = dict(format="pair-continuation-v1", model_sha256=content_hash(model), place="dry")
    assert default.model_sha256 == content_hash(old)
    simple = forecast_continuation(**payload(), model=model, place="dry", rule="simple")
    assert simple.model_sha256 == content_hash(dict(old, rule="simple"))
    with pytest.raises(ContractError, match="unknown_continuation_rule"):
        forecast_continuation(**payload(), model=model, place="dry", rule="own")


@pytest.mark.parametrize("rule", ["peers", "simple"])
@pytest.mark.parametrize("last", [None, 0])
def test_unknown_or_negative_predecessor_keeps_direct_forecast(model, last, rule):
    doc = payload(last)
    reference = forecast_channels(**doc, model=model.base, place="dry")
    candidate = forecast_continuation(**doc, model=model, place="dry", rule=rule)
    assert candidate.probability == reference.probability
    assert candidate.model_sha256 != reference.model_sha256


def test_support_and_time_checks(model):
    thin = forecast_continuation(**payload(fill=None), model=model, place="dry")
    assert thin.reason == "insufficient_observation" and thin.probability is None
    for cut in [CUT - DAY, CUT + DAY / 2, CUT + DAY * 365]:
        with pytest.raises(ContractError):
            forecast_continuation(**payload(as_of=cut), place="dry", model=model)
    with pytest.raises(ContractError, match="unknown_channel_place"):
        forecast_continuation(**payload(), model=model)
    with pytest.raises(ContractError, match="january"):
        fit_continuation({"dry": history()}, as_of=CUT + DAY)
    row = history()
    row["start"] += DAY
    with pytest.raises(ContractError, match="future_channel_history"):
        fit_continuation({"dry": row}, as_of=CUT)
    for key in ("a", "b"):
        row[key].pop()
    with pytest.raises(ContractError, match="one_year_and_context"):
        fit_continuation({"dry": row}, as_of=CUT)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.update(format="unrecognized"),
        lambda m: m["base"].update(window_us=1),
        lambda m: m["counts"].pop(),
        lambda m: m["counts"].reverse(),
        lambda m: m["counts"][0].update(repeats=True),
        lambda m: m["counts"][0].update(repeats=21),
        lambda m: m["counts"][0].update(repeats=0, opportunities=0),
        lambda m: m["counts"][2].update(opportunities=5),
        lambda m: m["counts"][0]["days"].__setitem__(1, 30),
        lambda m: m["counts"][0]["hits"].__setitem__(0, 9),
        lambda m: m["counts"][0]["hits"].__setitem__(0, False),
        lambda m: m["counts"][0].update(other=1),
    ],
)
def test_reject_malformed_model(model, change):
    doc = model.to_dict()
    change(doc)
    with pytest.raises(ContractError):
        ContinuationModel(**doc)


def test_continuation_cli(tmp_path, capsys, model):
    from coactivity.cli import main

    doc = payload()
    saved, past = tmp_path / "model.json", tmp_path / "past.json"
    saved.write_text(json.dumps(model.to_dict()))
    past.write_text(json.dumps(doc, default=lambda d: d.isoformat()))
    args = [
        "forecast",
        str(past),
        "--method",
        "continuation",
        "--model",
        str(saved),
        "--place",
        "dry",
    ]
    assert main(args) == 0
    got = json.loads(capsys.readouterr().out)
    assert got == forecast_continuation(**doc, model=model, place="dry").to_dict()
    assert main([*args, "--rule", "simple"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got == forecast_continuation(**doc, model=model, place="dry", rule="simple").to_dict()
    direct = tmp_path / "direct.json"
    direct.write_text(json.dumps(model.base.to_dict()))
    signals = [*args[:3], "all_signals", "--model", str(direct), "--place", "dry"]
    assert main(signals) == 0 and capsys.readouterr().out
    for bad in (args[:4], args[:-2], args[:3] + ["all_signals"] + args[4:], [*signals, "--rule", "simple"], [*args, "--rule", "own"]):
        assert main(bad) == 2
        assert json.loads(capsys.readouterr().err)["error"]
    saved.write_text(json.dumps(model.base.to_dict()))
    assert main(args) == 2
    assert json.loads(capsys.readouterr().err)["error"]


def test_tied_peers_use_place_name_even_after_reordering_json():
    fitted = fit_continuation(
        {"dry": history(), "a": history(range(20)), "b": history(range(0, 40, 2))},
        as_of=CUT,
    )
    a, b, _ = fitted.counts
    assert (a.opportunities, a.repeats, b.opportunities, b.repeats) == (20, 19, 20, 0)
    reordered = json.loads(json.dumps(fitted.to_dict()))
    reordered["counts"].reverse()
    reordered["base"]["places"].reverse()
    # Excluding 'a' leaves zero repeats, so the direct estimate must stand.
    direct = forecast_channels(**payload(), model=fitted.base, place="dry")
    for loaded in (fitted, ContinuationModel(**reordered)):
        result = forecast_continuation(**payload(), model=loaded, place="dry")
        assert result.probability == direct.probability
