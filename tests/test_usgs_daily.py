"""The daily-values API, read from recorded pages."""

import copy
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
# Two pages recorded on 23 December 2026, five days of one gauge, three per page.
PAGES = json.loads((ROOT / "tests/data/usgs_daily_pages.json").read_text(encoding="utf-8"))
SITE, START, END = "09306200", date(2000, 1, 1), date(2000, 1, 5)


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks/pair_forecast"))
    import history_sites
    import usgs_daily

    return usgs_daily, history_sites


def reader(pages, seen=None):
    queue = copy.deepcopy(pages)

    def get(url):
        if seen is not None:
            seen.append(url)
        return queue.pop(0)

    return get


def test_pages_become_a_file_the_study_reader_accepts(modules):
    usgs_daily, history_sites = modules
    seen = []
    raw = usgs_daily.fetch(SITE, START, END, reader(PAGES, seen))
    assert "monitoring_location_id=USGS-" + SITE in seen[0]
    assert "time=2000-01-01%2F2000-01-05" in seen[0]
    assert seen[1] == PAGES[0]["links"][0]["href"]
    flow = history_sites.flow(raw, date(2000, 1, 7))
    np.testing.assert_array_equal(flow, [26.0, 26.0, 25.0, 23.0, 23.0, np.nan])


@pytest.mark.parametrize(
    "key,value",
    [("monitoring_location_id", "USGS-1"), ("statistic_id", "00001"), ("time_series_id", "x")],
)
def test_a_foreign_or_second_series_is_rejected(modules, key, value):
    usgs_daily, _ = modules
    pages = copy.deepcopy(PAGES)
    pages[1]["features"][0]["properties"][key] = value
    with pytest.raises(ValueError):
        usgs_daily.fetch(SITE, START, END, reader(pages))


def test_a_missing_value_stays_missing(modules):
    usgs_daily, history_sites = modules
    pages = copy.deepcopy(PAGES)
    pages[0]["features"][0]["properties"]["value"] = None  # 4 January
    raw = usgs_daily.fetch(SITE, START, END, reader(pages))
    assert np.isnan(history_sites.flow(raw, date(2000, 1, 6))[3])


@pytest.mark.parametrize("api,host", [("ogc", "api.waterdata.usgs.gov"), ("legacy", "waterservices.usgs.gov")])
def test_selection_can_use_either_service(modules, monkeypatch, tmp_path, api, host):
    usgs_daily, history_sites = modules
    urls = []

    def old(url, path):
        urls.append(url)
        path.write_bytes(usgs_daily.as_rdb(SITE, {"2000-01-01": "1"}))
        return path.read_bytes()

    def new(site, start, end, get=None):
        urls.append(usgs_daily.url(site, start, end))
        return usgs_daily.as_rdb(site, {"2000-01-01": "1"})

    monkeypatch.setattr(history_sites, "DAILY_API", api)
    monkeypatch.setattr(history_sites, "download", old)
    monkeypatch.setattr(usgs_daily, "fetch", new)
    history_sites.river_share([SITE, SITE], tmp_path, date(2026, 1, 1))
    assert urls and all(host in url for url in urls)
    assert (tmp_path / f"{SITE}.rdb").exists()
