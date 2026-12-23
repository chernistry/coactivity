"""Nested gauges, checked on recorded NLDI downstream navigation."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Responses of 23 December 2026, reduced to the gauges named in this file.
# A null entry is a gauge for which the service returned 404.
RECORDED = json.loads((ROOT / "tests/data/nldi_downstream.json").read_text(encoding="utf-8"))
NESTED = [("09306200", "09306290"), ("09485700", "09486520"), ("14044000", "14046000")]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks/pair_forecast"))
    import channel_sites
    import nested

    return nested, channel_sites


def fetch(url):
    site = url.split("/USGS-")[1].split("/")[0]
    assert "/navigation/DM/nwissite?" in url
    return RECORDED[site]


@pytest.mark.parametrize("pair", NESTED)
def test_nested_pairs_are_found_in_either_order(modules, pair):
    nested, _ = modules
    assert nested.relation(*pair, fetch) == "nested"
    assert nested.relation(*pair[::-1], fetch) == "nested"


def test_separate_and_unknown(modules):
    nested, _ = modules
    assert nested.relation("11136800", "11140000", fetch) == "separate"
    assert nested.relation("10265150", "11140000", fetch) == "unknown"


def test_selection_skips_a_nested_pair(modules, monkeypatch, tmp_path):
    nested, channel_sites = modules
    a, b = NESTED[0]
    catalog = {a: dict(where=(40.0, -108.0), basin="1"), b: dict(where=(40.1, -108.1), basin="2")}
    monkeypatch.setattr(channel_sites.rules, "river_share", lambda *args: pytest.fail("downloaded"))
    result = channel_sites.choose_rivers(
        {"14": catalog}, [(0.0, 0.0)], tmp_path, relation=lambda x, y: nested.relation(x, y, fetch)
    )
    assert result["14"]["chosen"] == []
    assert [row["status"] for row in result["14"]["log"]] == ["nested", "nested"]
