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
