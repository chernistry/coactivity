"""A safeguard that no prediction exercised is reported as not tested."""

from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "benchmarks/pair_forecast"


@pytest.fixture
def safeguard(monkeypatch):
    monkeypatch.syspath_prepend(str(FOLDER))
    from safeguard import safeguard

    return safeguard


@pytest.mark.parametrize(
    "passed,changed,expected",
    [
        (True, 0, "not tested"),
        (False, 0, "not tested"),
        (True, 1, "passed"),
        (False, 1, "failed"),
    ],
)
def test_status_needs_a_changed_prediction(safeguard, passed, changed, expected):
    assert safeguard(passed, changed) == expected


def test_a_negative_count_is_rejected(safeguard):
    with pytest.raises(ValueError, match="negative"):
        safeguard(True, -1)


def test_study_report_line(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(FOLDER))
    from safeguard import report_weather

    report_weather(dict(weather=True), dict(cold=dict(changed=0)))
    report_weather(dict(weather=True), dict(cold=dict(days=0)))
    report_weather(dict(weather=False), dict(cold=dict(changed=2)))
    assert capsys.readouterr().out.splitlines() == [
        "weather safeguard: not tested (0 predictions changed)",
        "weather safeguard: not tested (0 predictions changed)",
        "weather safeguard: failed (2 predictions changed)",
    ]
