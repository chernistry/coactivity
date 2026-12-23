"""The daily-values API, read from recorded pages."""

import copy
from email.message import Message
import http.client
import io
import json
from datetime import date
from pathlib import Path
import urllib.error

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


def test_approval_and_qualifiers_are_kept(modules):
    usgs_daily, _ = modules
    pages = copy.deepcopy(PAGES)
    last = pages[0]["features"][0]["properties"]  # 4 January
    last.update(approval_status="Provisional", qualifier=["ESTIMATED", "ICE"])
    rows = usgs_daily.fetch(SITE, START, END, reader(pages)).decode().splitlines()[3:]
    codes = {r.split("\t")[2]: r.split("\t")[4] for r in rows}
    assert codes["2000-01-04"] == "P:ESTIMATED:ICE"
    assert codes["2000-01-01"].split(":")[0] == "A"


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def broken(status, wait=None):
    headers = Message()
    if wait:
        headers["Retry-After"] = wait
    return urllib.error.HTTPError("https://example.org", status, "", headers, io.BytesIO())


@pytest.mark.parametrize(
    "first,waits",
    [
        (broken(429, "7"), [7]),
        (broken(429, "999999"), [120]),
        (broken(503), [1]),
        (http.client.IncompleteRead(b""), [1]),
        (TimeoutError(), [1]),
        (Reply(b"<html>"), [1]),
    ],
)
def test_a_busy_or_broken_reply_is_repeated_after_a_wait(modules, monkeypatch, first, waits):
    usgs_daily, _ = modules
    queue, slept = [first, Reply(b'{"ok": 1}')], []

    def reply(request, timeout):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(usgs_daily.urllib.request, "urlopen", reply)
    assert usgs_daily.get("https://example.org", slept.append) == {"ok": 1}
    assert slept == waits


@pytest.mark.parametrize("status,tries", [(400, 1), (404, 1), (500, 5)])
def test_a_refused_request_is_not_repeated(modules, monkeypatch, status, tries):
    usgs_daily, _ = modules
    seen = []

    def reply(request, timeout):
        seen.append(request)
        raise broken(status)

    monkeypatch.setattr(usgs_daily.urllib.request, "urlopen", reply)
    with pytest.raises(urllib.error.HTTPError):
        usgs_daily.get("https://example.org", lambda seconds: None)
    assert len(seen) == tries


def test_the_key_goes_only_to_the_service_that_issued_it(modules, monkeypatch):
    usgs_daily, _ = modules
    sent = []

    def reply(request, timeout):
        sent.append(request.get_header("X-api-key"))
        return Reply(b"{}")

    monkeypatch.setenv("API_USGS_PAT", "test-key")
    monkeypatch.setattr(usgs_daily.urllib.request, "urlopen", reply)
    usgs_daily.get(usgs_daily.url(SITE, START, END))
    usgs_daily.get("https://api.water.usgs.gov/nldi")
    assert sent == ["test-key", None]


@pytest.mark.parametrize("case", ["two series", "one day twice", "no values"])
def test_a_gauge_without_one_series_is_incomplete_and_not_stored(modules, monkeypatch, tmp_path, case):
    usgs_daily, history_sites = modules
    pages = copy.deepcopy(PAGES)
    if case == "two series":
        pages[1]["features"][0]["properties"]["time_series_id"] = "x"
    elif case == "one day twice":
        pages[1]["features"][0]["properties"]["time"] = pages[0]["features"][0]["properties"]["time"]
    else:
        pages = [dict(features=[], links=[])]
    real = usgs_daily.fetch
    monkeypatch.setattr(history_sites, "DAILY_API", "ogc")
    monkeypatch.setattr(usgs_daily, "fetch", lambda *args: real(*args, reader(pages)))
    assert history_sites.river_share([SITE, SITE], tmp_path, date(2026, 1, 1)) == [0.0]
    assert not list(tmp_path.iterdir())


def test_an_unknown_gauge_of_the_older_service_is_incomplete(modules, monkeypatch, tmp_path):
    _, history_sites = modules
    monkeypatch.setattr(history_sites, "DAILY_API", "legacy")
    monkeypatch.setattr(history_sites, "download", lambda url, path: None)
    assert history_sites.river_share([SITE, SITE], tmp_path, date(2026, 1, 1)) == [0.0]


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
        path.write_bytes(usgs_daily.as_rdb(SITE, {"2000-01-01": ("1", "A")}))
        return path.read_bytes()

    def new(site, start, end, get=None):
        urls.append(usgs_daily.url(site, start, end))
        return usgs_daily.as_rdb(site, {"2000-01-01": ("1", "A")})

    monkeypatch.setattr(history_sites, "DAILY_API", api)
    monkeypatch.setattr(history_sites, "download", old)
    monkeypatch.setattr(usgs_daily, "fetch", new)
    history_sites.river_share([SITE, SITE], tmp_path, date(2026, 1, 1))
    assert urls and all(host in url for url in urls)
    assert (tmp_path / f"{SITE}.rdb").exists()
