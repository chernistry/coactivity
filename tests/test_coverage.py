"""Exhaustive finite-grid reference, missingness and boundary controls."""

import json
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path

import pytest

from coactivity.cli import main
from coactivity.coverage import coverage_run
from coactivity.schema import ContractError

EPOCH = datetime(2030, 12, 1, tzinfo=timezone.utc)
PAIR = ("dispatch", "queue")


def span(start, stop):
    return [EPOCH + timedelta(microseconds=i) for i in (start, stop)]


def channel(mask, period):
    return dict(
        covered=[span(i, i + 1) for i in range(3) if mask >> i & 1],
        events=[] if period is None else [span(*period)],
    )


def episode(a, b, name="service"):
    return dict(episode_id=name, window=span(0, 3), a=a, b=b)


def possibilities(mask, period):
    # Choose each possible time of the documented event and every subset
    # of blind ticks for additional, unobserved arrivals.
    outcomes = set()
    for seen in [None] if period is None else range(*period):
        for hidden in range(8):
            if hidden & mask:
                continue
            ticks = [i for i in range(3) if hidden >> i & 1 or i == seen]
            outcomes.add(min(ticks) if ticks else None)
    return outcomes


def test_all_three_tick_worlds():
    configs = list(
        product(range(8), [None, (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
    )
    outcomes = {k: possibilities(*k) for k in configs}
    for left, right in product(configs, repeat=2):
        result = coverage_run([episode(channel(*left), channel(*right))], actors=PAIR)
        worlds = list(product(outcomes[left], outcomes[right]))
        counts = {int(a is not None and b is not None) for a, b in worlds}
        assert (result.lower, result.upper) == (min(counts), max(counts))
        (item,) = result.episodes
        assert item.joint_covered_us == bin(left[0] & right[0]).count("1")
        if not result.upper:
            expected = "not_applicable"
        elif not result.lower:
            expected = "unresolved"
        elif all(a < b for a, b in worlds):
            expected = "a_first"
        elif all(b < a for a, b in worlds):
            expected = "b_first"
        else:
            expected = "unresolved"
        assert item.order == expected


def test_duplicate_spans_and_mixed_offsets():
    a = channel(7, (0, 3))
    a["covered"].extend([span(0, 3), span(1, 3)])
    a["events"].append(span(0, 1))
    row = episode(a, channel(7, (1, 2)))
    row["window"][0] = "2030-12-01T02:00:00+02:00"
    one = coverage_run([row], actors=PAIR)
    assert one.episodes[0].a.gaps == ()
    assert one.episodes[0].joint_covered_us == 3
    assert one.episodes[0].order == "a_first"
    a["covered"].reverse()
    a["events"].reverse()
    assert one == coverage_run([row], actors=PAIR)
    a["events"].pop(0)
    two = coverage_run([row], actors=PAIR)
    assert two.snapshot != one.snapshot and two.episodes[0].order == "unresolved"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        [],
        ["2031-04-01", "2031-04-02"],
        span(2, 2),
        span(2, 1),
        span(-1, 3),
        span(2, 4),
    ],
)
def test_malformed_and_clipped_intervals_refused(bad):
    a = channel(7, None)
    a["covered"] = [bad]
    with pytest.raises(ContractError):
        coverage_run([episode(a, channel(7, None))], actors=PAIR)


def test_scope_and_bounds():
    row = episode(channel(0, None), channel(0, None))
    for args in (
        dict(actors=["a", "a"]),
        dict(actors=["a"]),
        dict(actors=PAIR, namespace="first_party"),
        dict(actors=PAIR, access_tier="unknown"),
    ):
        with pytest.raises(ContractError):
            coverage_run([row], **args)
    for cases in ([], [row, row], [row] * 10001, [dict(row, extra=None)]):
        with pytest.raises(ContractError):
            coverage_run(cases, actors=PAIR)
    run = coverage_run(
        [row],
        actors=PAIR,
        namespace="first_party",
        access_tier="authorized_first_party",
    )
    assert run.snapshot.access_tier == run.access_tier == "authorized_first_party"
    assert (run.lower, run.upper) == (0, 1)
    row["b"]["events"] = [span(0, 1)] * 100001
    with pytest.raises(ContractError, match="interval_limit"):
        coverage_run([row], actors=PAIR)


def test_cli_works_from_a_public_document(tmp_path, capsys):
    path = Path(__file__).resolve().parents[1] / "examples/coverage.json"
    assert main(["coverage", str(path)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert (data["lower"], data["upper"]) == (1, 2)
    assert [r["order"] for r in data["episodes"]] == [
        "unresolved",
        "not_applicable",
        "a_first",
    ]
    for text in [
        '{"actors":["private"],"actors":[]}',
        '{"actors":["private"],"episodes":1}',
        '{"access_tier":"private"}',
        "{",
    ]:
        bad = tmp_path / "broken.json"
        bad.write_text(text)
        assert main(["coverage", str(bad)]) == 2
        stream = capsys.readouterr()
        assert not stream.out and "private" not in stream.err


def test_stdin(monkeypatch, capsys):
    import io
    path = Path(__file__).resolve().parents[1] / "examples/coverage.json"
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(path.read_bytes())))
    assert main(["coverage", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["upper"] == 2
