"""Every stored study report has a replay record that matches the current sources exactly."""

import json
from pathlib import Path

import pytest

from benchmarks import replays

RECORDS = replays.stored()
REPORTS = {
    f"{folder}/{name}": script for script, _, folder, names in replays.STUDIES.values() for name in names
}


def test_every_report_has_a_record():
    assert RECORDS.keys() == REPORTS.keys()
    folders = {name.split("/")[0] for name in REPORTS}
    assert folders == {p.name for p in replays.RESEARCH.glob("*-results")}
    found = {p.relative_to(replays.RESEARCH).as_posix() for f in folders for p in (replays.RESEARCH / f).glob("*.json")}
    assert found == set(REPORTS)


@pytest.mark.parametrize("name", REPORTS)
def test_report_and_sources_are_those_of_the_replay(name):
    record = RECORDS[name]
    assert record["script"] == REPORTS[name]
    assert record["report_sha256"] == replays.sha(replays.RESEARCH / name)
    assert record["source_sha256"] == replays.sources(replays.ROOT / record["script"])


@pytest.mark.parametrize("study", ["onset", "fresh-river"])
def test_the_stored_report_names_the_stored_station_list(study):
    report = json.loads((replays.RESEARCH / f"{study}-results/public.json").read_text(encoding="utf-8"))
    assert report["protocol"]["sites_sha256"] == replays.sha(replays.RESEARCH / f"{study}-sites.json")


def test_the_stored_holdout_names_the_stored_development_result():
    folder = replays.RESEARCH / "community-selection-results"
    holdout = json.loads((folder / "holdout.json").read_text(encoding="utf-8"))
    assert holdout["development_sha256"] == replays.sha(folder / "development.json")


def test_sources_follow_indirect_and_relative_imports():
    found = replays.sources(replays.ROOT / "benchmarks/pair_forecast/repeat_confirm.py")
    assert {
        "benchmarks/pair_forecast/repeat_confirm.py",
        "benchmarks/pair_forecast/short_study.py",
        "benchmarks/pair_forecast/ghcn.py",
        "coactivity/channels.py",
        "coactivity/continuation.py",
    } <= found.keys()
    community = replays.sources(replays.ROOT / replays.COMMUNITY)
    assert {"benchmarks/community_selection/methods.py", "coactivity/communities.py"} <= community.keys()
    assert not any(Path(name).name in ("__init__.py", "_version.py") for name in [*found, *community])


def test_only_digests_and_versions_are_ignored(tmp_path):
    old = tmp_path / "old.json"
    new = tmp_path / "new.json"
    old.write_text('{"protocol": {"code_sha256": {"a": "1"}, "versions": {"numpy": "1"}, "draws": 5}, "x": 1.0}')
    new.write_text('{"protocol": {"code_sha256": {"a": "2"}, "versions": {"numpy": "2"}, "draws": 5}, "x": 1.0}')
    assert replays.content(old) == replays.content(new)
    new.write_text('{"protocol": {"code_sha256": {"a": "2"}, "versions": {"numpy": "2"}, "draws": 6}, "x": 1.0}')
    assert replays.content(old) != replays.content(new)
    new.write_text('{"protocol": {"draws": 5}, "x": 1.0000001}')
    assert replays.content(old) != replays.content(new)
