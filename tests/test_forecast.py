"""Synthetic, finite-grid controls for one-window forecasts."""

from datetime import datetime, timedelta, timezone
import json
import math

import pytest

from coactivity.forecast import forecast_next, read_model, VERSION, LINEAR
from coactivity.schema import ContractError

START = datetime(2001, 1, 1, tzinfo=timezone.utc)
STEP = timedelta(hours=1)
END = START + 64 * STEP


def history(bits):
    rows = []
    for i, bit in enumerate(bits):
        window = [START + i * STEP, START + (i + 1) * STEP]
        a = dict(
            covered=[] if bit == "?" else [window],
            events=[window] if bit == "1" else [],
        )
        b = dict(covered=[], events=[window])
        rows.append(dict(episode_id=f"window-{i}", window=window, a=a, b=b))
    return rows


def model():
    return dict(
        format=LINEAR, mean=[0] * 46, scale=[1] * 46, weight=[1] + [0] * 45, bias=0
    )


def run(x, cutoff=END, actors=("input", "output"), estimator=None):
    return forecast_next(
        x,
        actors=actors,
        as_of=cutoff,
        model=model() if estimator is None else estimator,
    )


def test_replay_and_closed_form():
    rows = history("1?00" * 16)
    f = run(rows)
    assert f == run(rows[::-1])
    assert (f.start, f.stop) == (END, END + STEP)
    assert (f.positives, f.unknown, f.observed) == (16, 16, 48)
    assert f.reference_rate == 16.5 / 49
    assert f.probability == pytest.approx(1 / (1 + math.exp(-16.5 / 49)))
    assert f.reason is None
    other = run(rows, actors=("pump", "flow"))
    assert other.probability == f.probability
    assert other.snapshot.provenance_id != f.snapshot.provenance_id
    assert f.scope == "experimental_nonpersonal_process_signals_only"
    assert len(f.model_sha256) == 64
    json.dumps(f.to_dict(), allow_nan=False)


def test_mlp_and_weight_receipt():
    rows = history("01" * 32)
    data = dict(
        format=VERSION,
        mean=[0] * 46,
        scale=[1] * 46,
        hidden=[[0] * 24 for _ in range(46)],
        bias=[1] + [0] * 23,
        output=[1] + [0] * 23,
        intercept=0,
    )
    f = run(rows, estimator=data)
    assert f.probability == pytest.approx(1 / (1 + math.exp(-math.tanh(1))))
    data["intercept"] = 1
    assert run(rows, estimator=data).model_sha256 != f.model_sha256


@pytest.mark.parametrize(
    "bits,reason",
    [
        ("?" * 33 + "0" * 31, "insufficient_observation"),
        ("1" * 56 + "?" * 8, "stale_history"),
        ("?" * 64, "insufficient_observation"),
        ("?" * 32 + "1" * 32, None),
        ("0" * 64, None),
        ("1" * 57 + "?" * 7, None),
    ],
)
def test_abstain(bits, reason):
    f = run(history(bits))
    assert f.reason == reason
    assert (f.probability is None) == (reason is not None)
    assert (f.reference_rate is None) == (reason is not None)


def test_no_future_gaps_overlaps_or_implicit_adjustment():
    rows = history("1" * 64)
    for cutoff in [END - STEP, END + STEP, END.replace(tzinfo=None)]:
        with pytest.raises(ContractError):
            run(rows, cutoff)
    for bad in [
        rows[1:],
        rows + [rows[0]],
        rows[:-1] + [dict(rows[0], episode_id="another")],
    ]:
        with pytest.raises(ContractError):
            run(bad)
    rows[30]["window"][1] -= timedelta(minutes=2)
    with pytest.raises(ContractError):
        run(rows)


@pytest.mark.parametrize(
    "change",
    [
        {"format": "unknown"},
        {"bias": False},
        {"bias": "0.5"},
        {"mean": [0]},
        {"scale": [0] * 46},
        {"bias": float("nan")},
        {"bias": 1e6},
        {"extra": True},
        {"weight": [float("inf")] * 46},
    ],
)
def test_invalid_coefficients(change):
    with pytest.raises(ContractError):
        run(history("?" * 64), estimator={**model(), **change})


def test_read_local(tmp_path):
    p = tmp_path / "model.json"
    p.write_text(json.dumps(model()))
    assert read_model(p) == model()
    for sample in [b'{"a":0,"a":0}', b"{", b"1" * 131073, b"\xff"]:
        p.write_bytes(sample)
        with pytest.raises(ContractError):
            read_model(p)


def test_boosted_matches_numeric_reference_and_abstains(monkeypatch):
    from coactivity import boost

    def call(bits):
        return boost.forecast_boosted(history(bits), actors=("a", "b"), as_of=END)

    for bits, expected in [
        ("01?1" * 16, 0.13272027),
        ("1" * 64, 0.83177093),
        ("0" * 64, 0.10875843),
        ("01" * 32, 0.09651879),
    ]:
        result = call(bits)
        assert result.probability == pytest.approx(expected, abs=1e-8)
        assert result == call(bits)
    monkeypatch.setattr(boost, "_DIGEST", "0" * 64)
    with pytest.raises(ContractError, match="forecast_asset_mismatch"):
        call("0" * 64)
    assert call("?" * 64).reason == "insufficient_observation"
    assert call("0" * 56 + "?" * 8).reason == "stale_history"


def test_split_ties_and_leaf_contributions():
    import numpy as np
    from coactivity.boost import _evaluate

    m = {"bias": 0.5, "trees": [[[0, 0.5, 1, 2], -1, 1], [0.5]]}
    out = _evaluate(m, np.array([[0.5], [0.50001]]))
    np.testing.assert_allclose(out, [0.5, 1 / (1 + math.exp(-2))])


def test_forecast_cli(tmp_path, capsys):
    from coactivity.cli import main
    from coactivity.online import forecast_online
    from coactivity.boost import forecast_boosted

    path = tmp_path / "example.json"
    payload = dict(actors=["clock", "light"], episodes=history("01?1" * 16), as_of=END)
    path.write_text(json.dumps(payload, default=lambda d: d.isoformat()))
    for method in ("mixture", "changepoint", "history", "boosted"):
        args = ["forecast", str(path)]
        if method != "mixture":
            args += ["--method", method]
        assert main(args) == 0
        record = json.loads(capsys.readouterr().out)
        expected = (
            forecast_boosted(**payload)
            if method == "boosted"
            else forecast_online(**payload, method=method)
        )
        assert record == expected.to_dict()
        if method == "history":
            assert record["probability"] == record["reference_rate"] == 32.5 / 49
    for data in (
        "{}",
        '{"actors":[],"actors":[]}',
        '{"as_of":1}',
        '{"access_tier":"private"}',
        "{",
    ):
        path.write_text(data)
        assert main(["forecast", str(path)]) == 2
        assert json.loads(capsys.readouterr().err)["error"]


def test_rare_reference_and_calibration_cutoff(monkeypatch):
    from coactivity import rare

    def run_rare(bits, calibration=None):
        return rare.forecast_rare(
            history(bits), actors=("a", "b"), as_of=END, calibration=calibration
        )

    for bits, expected in [
        ("0" * 64, 0.0033749827496808455),
        ("1" + "0" * 63, 0.009342398148935303),
        ("0" * 63 + "1", 0.040851518211712165),
        ("?0" * 32, 0.00823886978747463),
        ("0" * 60 + "1" * 4, 0.4167413679333026),
    ]:
        assert run_rare(bits).probability == pytest.approx(expected, abs=1e-12)
    assert run_rare("?" * 33 + "1" * 31).reason == "insufficient_observation"
    assert run_rare("0" * 56 + "?" * 8).reason == "stale_history"
    assert run_rare("0" * 57 + "?" * 7).probability is not None
    data = rare.fit_rare_rate([0] * 32, as_of=END, prior_rate=0.01)
    assert run_rare("0" * 64, data).probability == pytest.approx(0.3 / 62)
    assert run_rare("0" * 64, data).model_sha256 != run_rare("0" * 64).model_sha256
    assert run_rare("?" * 64, data).probability is None
    future = rare.fit_rare_rate([0] * 32, as_of=END + STEP)
    with pytest.raises(ContractError, match="future_rare_calibration"):
        run_rare("0" * 64, future)
    monkeypatch.setattr(rare, "_DIGEST", "0" * 64)
    with pytest.raises(ContractError, match="rare_asset_mismatch"):
        run_rare("0" * 64)


def test_rare_monotone_map_and_prior():
    import numpy as np
    from coactivity.rare import fit_rare_calibration, fit_rare_rate, RareCalibration

    p = [0.05] * 100 + [0.002] * 100
    y = [1] * 10 + [0] * 190
    cal = fit_rare_calibration(p, y, as_of=END)
    assert cal.slope > 0
    adjusted = cal.calibrate([0.001, 0.01, 0.1])
    assert (np.diff(adjusted) > 0).all()
    assert RareCalibration(**json.loads(json.dumps(cal.to_dict()))) == cal
    inverse = fit_rare_calibration(p, y[::-1], as_of=END)
    assert inverse.slope == pytest.approx(0)
    np.testing.assert_allclose(inverse.calibrate(p), 10.5 / 201)
    for v in (0, 1):
        data = [v] * 32
        m = fit_rare_rate(data, as_of=END)
        np.testing.assert_allclose(m.calibrate([0.003, 0.006]), (32 * v + 0.5) / 33)
    with pytest.raises(ContractError):
        RareCalibration(**{**cal.to_dict(), "model_sha256": "unknown"})
    with pytest.raises(ContractError):
        cal.calibrate(np.ma.masked_all(4))


@pytest.mark.parametrize(
    "p,y,prior",
    [
        ([0.1] * 31, [0] * 31, None),
        ([0.1] * 32, [0] * 33, None),
        ([0.1] * 32, [float("nan")] * 32, None),
        ([0.1] * 32, [2] * 32, None),
        ([True] * 32, [0] * 32, None),
        ([0.1] * 32, [0] * 32, 1.1),
        ([0.1] * 32, [0] * 32, True),
        ([0.1] * 32, [0] * 32, "0.2"),
        ([0.1] * 32, [0] * 32, 10**500),
        ([0.1] * 32, [0] * 32, float("nan")),
        ([1.0] * 32, [0] * 32, None),
        ([0.0] * 32, [0] * 32, None),
    ],
)
def test_bad_rare_calibration(p, y, prior):
    from coactivity.rare import fit_rare_calibration

    with pytest.raises(ContractError):
        fit_rare_calibration(p, y, as_of=END, prior_rate=prior)


def test_rare_cli(tmp_path, capsys):
    from coactivity.cli import main
    from coactivity.rare import forecast_rare, fit_rare_calibration

    payload = dict(actors=["a", "b"], episodes=history("0" * 63 + "1"), as_of=END)
    path = tmp_path / "past.json"
    path.write_text(json.dumps(payload, default=lambda d: d.isoformat()))
    args = ["forecast", str(path), "--method", "rare"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == forecast_rare(**payload).to_dict()
    cal = fit_rare_calibration([0.002, 0.01] * 32, [0, 1] + [0] * 62, as_of=START)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps(cal.to_dict()))
    tail = ["--calibration", str(mapping)]
    assert main(args + tail) == 0
    assert (
        json.loads(capsys.readouterr().out)
        == forecast_rare(**payload, calibration=cal).to_dict()
    )
    assert main(args[:2] + tail) == 2
    for text in ("{}", '{"slope":2,"slope":4}', "[]", '{"executable":"ignored"}'):
        mapping.write_text(text)
        assert main(args + tail) == 2


@pytest.mark.parametrize("label,prior", [(1, 1 - 2**-53), (0, 5e-324)])
def test_rare_boundary_prior_preserves_finite_odds(label, prior):
    import warnings
    from coactivity.rare import fit_rare_rate, fit_rare_calibration

    y = [label] * 32
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        rate = fit_rare_rate(y, as_of=END, prior_rate=prior)
        mapping = fit_rare_calibration([0.1] * len(y), y, as_of=END, prior_rate=prior)
    expected = math.log(32 * label + 30 * prior) - math.log(
        32 * (1 - label) + 30 * (1 - prior)
    )
    assert math.isfinite(rate.offset)
    assert rate.offset == pytest.approx(expected)
    assert mapping.offset == pytest.approx(expected)
