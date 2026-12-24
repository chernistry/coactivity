"""Small synthetic checks of the river study in benchmarks/fresh_rivers. No network, no measured value."""

import calendar
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import date
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import threading
import time
from types import SimpleNamespace
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pytest
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks/fresh_rivers"))

import remote_zip  # noqa: E402
import river_data as data  # noqa: E402
import river_intervals as intervals  # noqa: E402
import river_methods as methods  # noqa: E402
import river_study as study  # noqa: E402

QUIET = {m: dict(verdict="no harm detected", harms=False) for m in ("spell", "g4e5", "simple")}
JANUARY_2000 = (date(2000, 1, 1) - data.FIRST).days
NEW_YEAR_2026 = calendar.timegm((2026, 1, 1, 0, 0, 0))


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(intervals, "DRAWS", 2000)
    monkeypatch.setattr(study, "OUT_DRAWS", 300)
    monkeypatch.setattr(study, "SEEDS", (1, 2))
    monkeypatch.setattr(study, "WORKERS", 1)


def table(gain, n_regions=12, n_years=10, per=40, seed=0, name="c"):
    """Rows where model m has log loss lower than ``direct`` by gain[m] on every changed row."""
    r = np.random.default_rng(seed)
    rows = n_regions * n_years * per
    y = (r.random(rows) < 0.6).astype(float)
    region = np.array([f"{name}:r{k % n_regions}" for k in range(rows)])
    year = 2010 + (np.arange(rows) // n_regions) % n_years
    month = 1 + (np.arange(rows) // (n_regions * n_years)) % 12
    base = 0.45 + 0.02 * r.standard_normal(rows)
    ones = np.ones(rows)
    d = dict(
        y=y, region=region, year=year.astype(float), month=month.astype(float), quarter=year * 4 + (month - 1) // 3,
        cold=ones, changed=ones, spell_changed=ones, pair=region, run=1 + np.arange(rows) % 10.0,
        place=np.zeros(rows), direct=base,
    )
    for m in study.MODELS[1:]:
        like = np.where(y == 1, base, 1 - base) * np.exp(gain.get(m, 0.0) + 0.01 * r.standard_normal(rows))
        like = np.clip(like, 1e-6, 1 - 1e-6)
        d[m] = np.where(y == 1, like, 1 - like)
    return {name: d}


@pytest.mark.parametrize("gain, heat, shape, expected", [
    (dict(spell=0.3, g4e5=0.2, simple=0.15, mixture=0.2), "no harm detected", {}, "adopt spell (better"),
    (dict(spell=0.3, g4e5=0.2, simple=0.15, mixture=0.2), "harm detected", {}, "adopt spell for river floods only"),
    (dict(spell=0.2, g4e5=0.2, simple=0.1, mixture=0.1), "no harm detected", {}, "adopt spell (not worse"),
    (dict(spell=0.2, g4e5=0.3, simple=0.1, mixture=0.1), "no harm detected", {}, "S2"),
    (dict(spell=0.2, g4e5=0.1, simple=0.1, mixture=0.25), "no harm detected", {}, "S3"),
    (dict(spell=0.2, g4e5=0.1, simple=0.25, mixture=0.1), "no harm detected", {}, "S4"),
    (dict(spell=0.01), "no harm detected", {}, "S1 not met"),  # below five percent is not a gain
    (dict(spell=0.3, g4e5=0.2, simple=0.1, mixture=0.1), "no harm detected", dict(n_regions=6), "underpowered"),
])
def test_every_outcome_of_the_shipping_rule(gain, heat, shape, expected):
    hot = dict(QUIET, spell=dict(verdict=heat, harms=heat == "harm detected"))
    verdict = study.verdict_s(table(gain, **shape), hot)["verdict"]
    assert verdict.startswith(expected) or verdict.endswith(expected), verdict


def test_rules_for_the_released_forecast_and_for_heat():
    assert study.verdict_i(table(dict(g4e5=0.3, mixture=0.1)))["verdict"] == "met"
    assert study.verdict_i(table(dict(g4e5=0.1, mixture=0.3)))["verdict"].startswith("not met")
    assert study.verdict_ii(table(dict(g4e5=0.3, simple=0.1)), QUIET)["verdict"] == "gate justified"
    same = study.verdict_ii(table(dict(g4e5=0.1, simple=0.1)), QUIET)
    assert same["verdict"].endswith("recommend the simple model over G4E5")
    assert study.verdict_iii(table(dict(g4e5=0.2)))["verdict"] == "met"
    assert study.verdict_iii(table({}))["verdict"] == "not established"
    # Each forecast is judged on its own changed rows; one that changes nothing is not tested.
    hot = table(dict(simple=-0.3, spell=0.3))
    hot["c"]["g4e5"] = hot["c"]["direct"].copy()
    verdicts = study.verdict_heat(hot)
    assert verdicts["g4e5"] == dict(changed=0, harms=False, verdict="not tested")
    assert verdicts["simple"]["harms"] and verdicts["spell"]["verdict"] == "gain on heat"


def test_a_gain_needs_every_seed_and_harm_needs_one(monkeypatch):
    fixed = dict(mean=0.0, share_ge_0=0.5, sd=1.0, level=0.95, unit="x")

    def by_seed(chosen, level, n_draws, seed):
        return dict(fixed, low=-1.0 if seed == 1 else 0.1, high=-0.1 if seed == 1 else 1.0)

    monkeypatch.setattr(intervals, "stratified", by_seed)
    result = study.stable(table({}), "spell", "direct", "cold", 0, 0.95)
    assert not result["met"] and result["harm"] and result["marginal"]


def test_strata_share_the_quarters_and_not_the_regions():
    rng = np.random.default_rng(0)
    region, quarter = np.repeat(np.arange(8), 40), np.tile(np.arange(40), 8)
    effect = rng.standard_normal(40)
    one = intervals.table(region, quarter, effect[quarter] + 0.1 * rng.standard_normal(320))
    alone = intervals.stratified([one], 0.95, 20_000, 1)
    twice = intervals.stratified([one, one], 0.95, 20_000, 1)
    # The same quarters are drawn in both strata, so a second copy adds almost no information.
    assert twice["sd"] > 0.95 * alone["sd"] and twice["mean"] == pytest.approx(alone["mean"])


def test_leaving_out_equals_scoring_the_remaining_rows():
    rows = {**table(dict(spell=0.3), per=6), **table(dict(spell=0.1), seed=1, name="d", n_years=6, per=6)}
    result = study.sensitivities(rows, "spell", "direct", "cold", 0.95, -0.1, draws=300)
    for unit in ("year", "region", "country"):
        for value, got in result[f"leave_one_{unit}_out"].items():
            def keep(name, d, unit=unit, value=value):
                if unit == "country":
                    return np.full(len(d["y"]), name != value)
                return d["year"] != int(value) if unit == "year" else d["region"] != value

            slow = study.interval(rows, "spell", "direct", "cold", 0, 0.95, seed=1, draws=300, keep=keep)
            assert [got[k] for k in ("mean", "low", "high")] == pytest.approx([slow[k] for k in ("mean", "low", "high")])


def test_one_year_that_carries_the_verdict_is_reported():
    rows = table({}, per=80)
    d, year = rows["c"], rows["c"]["year"] == 2013
    d["spell"] = np.where(year, np.where(d["y"] == 1, 0.95, 0.05), d["direct"])
    d["spell"][~year] *= 1 + 0.001 * np.random.default_rng(1).standard_normal((~year).sum())
    result = study.sensitivities(rows, "spell", "direct", "cold", 0.95, -0.01, draws=1000)
    assert result["fragile"] and "leave_one_year_out: 2013" in result["flips"]


def group(persistence, n_pairs=5):
    rng = np.random.default_rng(4)
    pairs = {}
    for k in range(n_pairs):
        wet = lfilter([1], [1, -persistence], rng.standard_normal(data.SIZE))
        pairs[f"p{k}"] = tuple(wet + 0.3 * rng.standard_normal(data.SIZE) for _ in range(2))
    return dict(pairs=pairs, region={k: f"r{int(k[1:]) % 4}" for k in pairs})


def test_splits_separate_the_days_on_which_the_other_rules_do_nothing():
    t = table(dict(simple=0.3, g4e5=0.2, spell=0.1, mixture=0.1), n_regions=4)  # one pair per region, 400 days each
    d = t["c"]
    r = [d["region"] == f"c:r{k}" for k in range(4)]
    for m, column, off in (("g4e5", "changed", r[0]), ("spell", "spell_changed", r[0] | r[1]), ("simple", "cold", r[3])):
        d[m] = np.where(off, d["direct"], d[m])
        if m != "simple":
            d[column] = 1.0 - off
    d["simple"] = np.where(r[2], np.where(d["y"] == 1, 0.9, 0.1), d["simple"])  # by far the best pair
    got = study.splits(t)
    assert {k: v["days"] for k, v in got["days"].items()} == {
        "all": 1200, "g4e5 acts": 800, "g4e5 idle": 400, "spell acts": 400, "spell idle": 800}
    idle = got["days"]["g4e5 idle"]
    assert idle["g4e5"] == idle["direct"] and idle["simple"][0] < idle["direct"][0]
    assert idle["events"] == d["y"][r[0]].sum()
    assert got["days"]["all"]["simple"][0] == pytest.approx(methods.losses(d["y"], d["simple"])[0][~r[3]].mean())
    pairs = got["gain"]["simple"]["pair"]
    assert (pairs["better"], pairs["equal"], pairs["worse"], pairs["largest"]) == (3, 1, 0, "c:r2")
    change = methods.losses(d["y"], d["simple"])[0] - methods.losses(d["y"], d["direct"])[0]
    assert pairs["share_of_largest"] == pytest.approx(change[r[2]].sum() / change.sum())
    assert got["simple_minus_mixture"]["mean"] == pytest.approx(
        got["days"]["all"]["simple"][0] - got["days"]["all"]["mixture"][0])
    d["g4e5"] = np.where(r[0], d["direct"], np.where(d["y"] == 1, 0.1, 0.9))  # worse on three pairs, idle on one
    assert study.splits(t)["gain"]["g4e5"]["pair"] == dict(better=0, equal=1, worse=3)  # no share of a gain that is none
    d["simple"] = d["direct"]
    assert study.splits(t) == {}


def test_main_writes_one_report_and_checks_the_folder_first(monkeypatch, tmp_path):
    rivers, heat = {name: group(0.85, 3) for name in ("spain", "sweden")}, dict(heat=group(0.85, 3))
    monkeypatch.setattr(study, "LAST_YEAR", dict(spain=2001, sweden=2001, heat=2001))
    monkeypatch.setattr(data, "load", lambda folder: (rivers, heat, []))
    out = tmp_path / "new/folder"
    study.main(["--data", "none", "--out", str(out)])
    report = json.loads((out / "public.json").read_text(encoding="utf-8"))
    assert report["spell"]["verdict"].startswith("underpowered")
    assert {"spain|cold", "sweden|cold", "all|cold"} <= report["levels"]["rivers"].keys()
    assert report["splits"]["rivers"]["days"]["all"]["days"] > 0
    for result in report["sensitivity"].values():
        assert result["leave_one_region_out"].keys() == {"regions", "lowest", "highest"}
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(data, "load", lambda folder: pytest.fail("read the data before checking the folder"))
    with pytest.raises(SystemExit):
        study.main(["--data", "none", "--out", str(out)])
    with pytest.raises(FileExistsError):
        study.main(["--data", "none", "--out", str(tmp_path / "file")])


def test_forecasts_do_not_use_the_same_or_later_days():
    past, last, days = group(0.85), {"syn": 2001}, np.arange(data.SIZE)
    d = study.score_panel({"syn": past}, last)[0]["syn"]
    # Days on which every rule acts: an event the day before, a cold month and open gates.
    acting = np.unique(d["day"][(d["spell_changed"] == 1) & (d["g4e5"] != d["direct"]) & (d["simple"] != d["direct"])])
    assert len(acting) > 20
    for day in acting[[0, len(acting) // 2, -1]]:
        seen = []
        for future in (1e9, -1e9):  # an event on every later day, or on none
            pairs = {k: tuple(np.where(days >= day, future, x) for x in v) for k, v in past["pairs"].items()}
            d = study.score_panel({"syn": dict(past, pairs=pairs)}, last)[0]["syn"]
            seen.append({(p, int(k)): tuple(d[m][i] for m in study.MODELS)
                         for i, (p, k) in enumerate(zip(d["place"], d["day"])) if k <= day})
        assert seen[0] == seen[1] and day in {k for _, k in seen[0]}


def test_independent_days_keep_the_gate_closed():
    open_, _ = study.score_panel({"syn": group(0.85)}, {"syn": 2003})
    d = open_["syn"]
    same = d["spell_changed"] == 0
    assert 0 < (~same).sum() and (d["cold"][~same] == 1).all()
    np.testing.assert_array_equal(d["spell"][same], d["direct"][same])
    closed, _ = study.score_panel({"syn": group(0.0)}, {"syn": 2003})
    assert study.changed_by(closed, "spell") == 0
    assert study.verdict_s(closed, QUIET)["verdict"] == "not tested"


def test_spell_model_rises_with_the_length_of_the_spell():
    rng = np.random.default_rng(6)
    run, place = rng.integers(1, 12, 400), rng.integers(0, 5, 400)
    y = (rng.random(400) < 0.4 + 0.04 * run).astype(float)
    fit = methods.fit_spell(run, y, place, 5)
    assert np.abs(methods.spell_objective(fit, run, y, place)[1]).max() < 1e-2
    point = rng.standard_normal(7) * 0.3
    slope = [(methods.spell_objective(point + h, run, y, place)[0] - methods.spell_objective(point - h, run, y, place)[0]) / 2e-6
             for h in np.eye(7) * 1e-6]
    np.testing.assert_allclose(slope, methods.spell_objective(point, run, y, place)[1], atol=1e-3)
    p = methods.predict_spell(fit, np.arange(1, 30), np.zeros(29, int))
    assert (np.diff(p) > 0).all() and 0 < p[0] < p[-1] < 1
    assert methods.spell_gate(np.ones(50)) and not methods.spell_gate(np.zeros(50)) and not methods.spell_gate(np.array([]))


def test_dry_rivers_and_short_records_are_left_out():
    rng = np.random.default_rng(7)
    wet = rng.random(data.SIZE)
    dry = np.where(np.arange(data.SIZE) % 60 == 0, 5.0, 0.0)
    assert study.usable_threshold(wet, True) and not study.usable_threshold(dry, True)
    full = np.ones(data.SIZE)
    for first, stop in ((0, JANUARY_2000), (JANUARY_2000, data.SIZE)):  # threshold decade, scored years
        for share, keep in ((0.12, False), (0.08, True)):
            gap = full.copy()
            gap[first:first + int(share * (stop - first))] = np.nan
            assert bool(study.covered(gap, full, 2025)) is keep


def test_readers_drop_doubtful_values_and_refuse_other_layouts(tmp_path):
    page, k = tmp_path / "page", JANUARY_2000
    page.write_text(
        "measure,dateTime,date,value,completeness,quality,qcode\n"
        "m,2000-01-01T09:00:00,2000-01-01,1.5,Complete,Good,\n"
        "m,2000-01-02T09:00:00,2000-01-02,2.5,Complete,Suspect,\n"
        "m,2000-01-03T09:00:00,2000-01-03,3.5,Incomplete,Good,\n"
        "m,2000-01-04T09:00:00,2000-01-04,,,Missing,\n"
        "m,2000-01-05T09:00:00,2000-01-05,-1,Complete,Good,\n"
    )
    np.testing.assert_array_equal(data.read_uk(page)[k:k + 5], [1.5] + [np.nan] * 4)
    page.write_text("<html>\n<body>Service unavailable</body>\n</html>\n")
    with pytest.raises(ValueError, match="unexpected columns"):
        data.read_uk(page)

    def row(day, value, code=20, station=None):
        return dict(date_obs_elab=f"2000-01-0{day}", resultat_obs_elab=value, code_qualification=code, code_station=station)

    page.write_text(json.dumps([row(1, 100.0), row(1, 999.0, station="X1"), row(2, 200.0, code=12), row(3, None)]))
    np.testing.assert_array_equal(data.read_fr(page)[k:k + 4], [100, np.nan, np.nan, np.nan])
    page.write_text(json.dumps([row(1, 1.0), row(1, 2.0)]))
    with pytest.raises(ValueError, match="two site rows"):
        data.read_fr(page)

    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("03_streamflow/streamflow_MLd.csv", "year,month,day,A1,B2\n2000,1,1,5.0,-99.99\n2000,1,2,,7\n")
    values = data.read_au(archive, ["A1", "B2"])
    np.testing.assert_array_equal([values[s][k:k + 2] for s in ("A1", "B2")], [[5, np.nan], [np.nan, 7]])
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("03/11111111_streamflow.txt", "year month day streamflow_m3s qual_control_by_ana qual_flag\n"
                                                 "2000 1 1 3.5 1 1\n2000 1 2 nan 1 1\n2000 1 3 4.5 1 3\n")
    np.testing.assert_array_equal(data.read_br(archive, ["11111111"])["11111111"][k:k + 3], [3.5, np.nan, np.nan])

    # measurement flag, then quality flag
    days = [(250, "  "), (260, " X"), (-9999, "  "), (270, "H ")] + [(100, "  ")] * 27
    page.write_text("USW00000001200001TMAX" + "".join(f"{v:5d}{flags} " for v, flags in days) + "\n")
    np.testing.assert_array_equal(data.read_heat(page, "USW00000001")[k:k + 5], [25, np.nan, np.nan, np.nan, 10])


def test_one_member_of_a_remote_archive_is_read_and_checked(tmp_path, monkeypatch):
    name = remote_zip.ROOT + "timeseries/csv/grdc/GRDC_1.csv"
    text = "date,dewpoint_temperature_2m_max,streamflow\n1989-12-31,1,9\n1990-01-01,1,0.25\n1990-01-02,1,\n1990-01-03,1,-1\n1990-01-04,1,0.0\n"
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("other.txt", "x" * 100)
        z.writestr(name, text)
    blob = memory.getvalue()
    monkeypatch.setattr(remote_zip, "fetch", lambda a, b, url=None: blob[a:b])
    monkeypatch.setattr(remote_zip, "SIZE", len(blob))
    entry = remote_zip.directory()[name]
    raw, body = remote_zip.member(entry)
    packed = remote_zip.as_gzip(entry, raw)
    assert body == text.encode() == gzip.decompress(packed)
    with pytest.raises(ValueError, match="differs"):
        remote_zip.member(entry[:4] + [entry[4] ^ 1])
    (tmp_path / "g.csv.gz").write_bytes(packed)
    np.testing.assert_array_equal(data.read_grdc(tmp_path / "g.csv.gz")[:4], [0.25, np.nan, np.nan, 0])


def test_only_a_station_file_that_the_source_lacks_may_be_absent(tmp_path):
    (tmp_path / "ghcn").mkdir()
    (tmp_path / "ghcn/x.dly").write_text("abc")
    good, lost = dict(sha256=hashlib.sha256(b"abc").hexdigest()), dict(error="HTTPError", status=404)

    def check(log, planned):
        (tmp_path / "downloads.json").write_text(json.dumps(log))
        return data.check_downloads(tmp_path, planned)

    assert check({"ghcn/x.dly": good, "ghcn/y.dly": lost}, ["ghcn/x.dly", "ghcn/y.dly"]) == {"ghcn/y.dly"}
    for log, planned, message in (
        ({"ghcn/x.dly": good}, ["ghcn/x.dly", "ghcn/y.dly"], "not downloaded"),
        ({"ghcn/x.dly": dict(error="HTTPError 500", status=500)}, ["ghcn/x.dly"], "download failed"),
        ({"ghcn/x.dly": dict(sha256="0")}, ["ghcn/x.dly"], "differs"),
        ({"au/03_streamflow.zip": lost}, ["au/03_streamflow.zip"], "download failed"),
        ({"grdc/GRDC_1.csv.gz": lost}, ["grdc/GRDC_1.csv.gz"], "download failed"),
    ):
        with pytest.raises((ValueError, SystemExit), match=message):
            check(log, planned)


def test_a_later_page_that_is_missing_is_an_error(monkeypatch):
    def pages(missing):
        def get(url):
            if url == missing:
                raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
            return json.dumps(dict(data=[url], next="second" if url == "first" else None)).encode()
        return get

    monkeypatch.setattr(data, "get", pages("none"))
    assert json.loads(data.fetch("fr/x.json", "first")) == ["first", "second"]
    monkeypatch.setattr(data, "get", pages("first"))
    with pytest.raises(urllib.error.HTTPError):
        data.fetch("fr/x.json", "first")
    monkeypatch.setattr(data, "get", pages("second"))
    with pytest.raises(RuntimeError):
        data.fetch("fr/x.json", "first")


def server(monkeypatch, *replies):
    """Give these replies (status, Retry-After, body) in turn, then repeat the last one.

    Returns a list that receives (address, second) of each request. Waiting only moves the clock.
    """
    asked, now = [], [0]

    def urlopen(request, timeout):
        asked.append((request.full_url, now[0]))
        status, after, body = replies[min(len(asked), len(replies)) - 1]
        if status < 400:
            return nullcontext(SimpleNamespace(status=status, read=lambda: body))
        raise urllib.error.HTTPError(request.full_url, status, "", {"Retry-After": after} if after else {}, None)

    def sleep(seconds):
        now[0] += seconds

    clock = SimpleNamespace(sleep=sleep, monotonic=lambda: now[0], time=lambda: NEW_YEAR_2026 + now[0])
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(remote_zip, "time", clock)
    monkeypatch.setattr(remote_zip, "NOT_BEFORE", {})
    return asked


@pytest.mark.parametrize("status, after, seconds, closed", [
    (403, None, [0], True),
    (404, None, [0], False),
    (408, None, [0, 10, 30, 60, 100], False),
    (500, None, [0, 10, 30, 60, 100], False),
    (503, None, [0, 10, 30, 60, 100], True),
    (429, "60", [0, 60, 120, 180, 240], True),
    (429, "Thu, 01 Jan 2026 00:01:00 GMT", [0, 60, 80, 110, 150], True),
    (429, "3600", [0], True),
    (429, "Thu, 01 Jan 2026 01:00:00 GMT", [0], True),
    (429, "Fri, 01 Jan 99999 00:00:00 GMT", [0, 10, 30, 60, 100], True),
    (429, "soon", [0, 10, 30, 60, 100], True),
    (429, "a Feb , a", [0, 10, 30, 60, 100], True),  # an IndexError in email.utils of Python 3.9
])
def test_requests_wait_for_a_busy_server_and_end_after_a_refusal(monkeypatch, status, after, seconds, closed):
    asked = server(monkeypatch, (status, after, b""))
    with pytest.raises(urllib.error.HTTPError):
        data.get("https://example.org/a")
    assert [second for _, second in asked] == seconds
    with pytest.raises(remote_zip.NotSent if closed else urllib.error.HTTPError):
        data.get("https://example.org/b")
    assert (len(asked) == len(seconds)) is closed
    with pytest.raises(urllib.error.HTTPError):
        data.get("https://example.com/a")  # another server


def test_a_server_that_is_busy_at_the_last_try_gets_no_more(monkeypatch):
    asked = server(monkeypatch, *[(500, None, b"")] * (remote_zip.ATTEMPTS - 1), (503, None, b""))
    with pytest.raises(urllib.error.HTTPError):
        data.get("https://example.org/a")
    with pytest.raises(remote_zip.NotSent):
        data.get("https://example.org/b")
    assert len(asked) == remote_zip.ATTEMPTS


def test_a_wait_holds_for_every_request_to_the_server(monkeypatch):
    asked = server(monkeypatch, (429, "60", b""), (200, None, b"body"))
    assert data.get("https://example.org/a") == b"body"
    remote_zip.NOT_BEFORE["example.org"] = 90  # set by another thread
    assert data.get("https://example.com/a") == data.get("https://example.org/b") == b"body"
    assert [second for _, second in asked] == [0, 60, 60, 90]


def test_a_refusal_during_a_wait_ends_it(monkeypatch):
    asked = server(monkeypatch, (429, "60", b""), (200, None, b"body"))

    def sleep(seconds):
        assert seconds < float("inf")
        remote_zip.NOT_BEFORE["example.org"] = float("inf")  # set by another thread

    monkeypatch.setattr(remote_zip.time, "sleep", sleep)
    with pytest.raises(remote_zip.NotSent):
        data.get("https://example.org/a")
    assert len(asked) == 1


@pytest.mark.parametrize("status, message", [(200, "partial"), (206, "short")])
def test_only_the_requested_range_is_accepted(monkeypatch, status, message):
    asked = server(monkeypatch, (status, None, b"another part"))
    with pytest.raises(OSError, match=message):
        remote_zip.fetch(0, 30)
    assert len(asked) == remote_zip.ATTEMPTS
    server(monkeypatch, (status, None, b"another part"), (206, None, b"x" * 30))
    assert remote_zip.fetch(0, 30) == b"x" * 30


def test_no_more_requests_to_a_server_that_refuses(monkeypatch, tmp_path):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    asked = server(monkeypatch, (403, None, b""))
    data.download(tmp_path)
    sent, at_once = Counter(address.split("/")[2] for address, _ in asked), data.AT_ONCE
    assert at_once["uk"] == 1
    assert sent["environment.data.gov.uk"] == 1 and 1 <= sent["hubeau.eaufrance.fr"] <= at_once["fr"]
    assert 1 <= sent["zenodo.org"] <= at_once["grdc"] + at_once["au"] + at_once["br"]
    assert 1 <= sent["www.ncei.noaa.gov"] <= at_once["ghcn"] and len(sent) == 4
    with pytest.raises(ValueError, match="download failed|not downloaded"):
        data.check_downloads(tmp_path, data.jobs())
    data.download(tmp_path)
    assert len(asked) > sum(sent.values())  # a later run asks again
    asked = server(monkeypatch, (404, None, b""))
    data.download(tmp_path)
    assert len(asked) == len(data.jobs())


def test_a_refusal_ends_the_downloads_that_other_threads_have_begun(monkeypatch, tmp_path, capsys):
    asked, together, end = [], threading.Barrier(data.AT_ONCE["fr"], timeout=20), time.monotonic() + 20

    def urlopen(request, timeout):
        asked.append(request.full_url)
        turn = together.wait()
        while turn and not remote_zip.NOT_BEFORE:  # the others get their replies after the refusal
            assert time.monotonic() < end
            time.sleep(0.001)
        if turn < 2:
            raise urllib.error.HTTPError(request.full_url, (403, 503)[turn], "", {}, None)
        page = json.dumps(dict(data=[], next=request.full_url + "?page=2")).encode()
        return nullcontext(SimpleNamespace(status=206, read=lambda: page))

    files = {f"fr/{k}.json": f"https://example.org/{k}" for k in range(9)}
    monkeypatch.setattr(data, "jobs", lambda: files)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    data.download(tmp_path)
    assert len(asked) == data.AT_ONCE["fr"] and not list(tmp_path.glob("fr/*"))
    assert "no more requests were sent to: example.org" in capsys.readouterr().out
    log = json.loads((tmp_path / "downloads.json").read_text())
    assert [entry["status"] for entry in log.values()] == [403]  # a file that was not asked for is not logged


def test_a_second_run_asks_only_for_missing_files(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr(data, "jobs", lambda: {f"au/{k}": f"https://example.org/{k}" for k in "abc"})
    monkeypatch.setattr(data, "get", lambda url: asked.append(url[-1]) or b"x")
    data.download(tmp_path)
    assert asked == ["a", "b", "c"]
    (tmp_path / "au/b").unlink()
    log = json.loads((tmp_path / "downloads.json").read_text())
    del log["au/c"]["sha256"]  # as after a failed try that left a part of the file
    (tmp_path / "downloads.json").write_text(json.dumps(log))
    asked.clear()
    data.download(tmp_path)
    assert asked == ["b", "c"]


def test_an_interrupted_download_asks_for_no_more_files(monkeypatch, tmp_path):
    asked, pools, ended = [], [], threading.Event()

    def get(url):
        asked.append(url)
        if len(asked) == 1:
            raise KeyboardInterrupt  # reaches the main thread as the result of this job
        assert ended.wait(20)
        return b"x"

    def pool(size):
        pools.append(ThreadPoolExecutor(size))
        return pools[-1]

    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr(data, "jobs", lambda: {f"au/{k}": f"https://example.org/{k}" for k in range(9)})
    monkeypatch.setattr(data, "get", get)
    monkeypatch.setattr(data, "ThreadPoolExecutor", pool)
    with pytest.raises(KeyboardInterrupt):
        data.download(tmp_path)
    ended.set()
    for each in pools:
        each.shutdown()  # waits for the request in progress
    assert len(asked) <= 2


def test_the_file_hashes_name_every_download():
    stored = json.loads((data.SITE_FILE.parent / "fresh-river-files.json").read_text(encoding="utf-8"))
    assert stored.keys() == data.jobs().keys()
    assert all(re.fullmatch("[0-9a-f]{64}", value) for value in stored.values())


def test_site_lists_agree_with_their_rules():
    rivers, heat = data.SITES["rivers"], data.SITES["heat"]
    pairs = [p for part in rivers.values() for p in part["pairs"]]
    gauges = Counter(s for p in pairs for s in p["pair"])
    assert (len(rivers), len(pairs), max(gauges.values())) == (20, 651, 1)
    regions = {}
    for country, part in rivers.items():
        assert len(part["pairs"]) >= 3 and 2009 < part["last_year"] <= 2025
        regions.setdefault(part["stratum"], set()).update((country, p["region"]) for p in part["pairs"])
        assert max(Counter(p["region"] for p in part["pairs"]).values()) <= 9
        for p in part["pairs"]:
            assert 0 < p["km"] <= 150 and all(130 <= area <= 12_950 for area in p["area_km2"])
            # the terms of these two countries exclude commercial use of gauge names
            assert p["names"] is None if country in ("belgium", "czechia") else len(p["names"]) == 2 and all(p["names"])
    assert len(regions) == 10 and min(map(len, regions.values())) >= 5
    assert all(50 <= p["km"] <= 150 for part in heat.values() for p in part["pairs"])
    stations = Counter(s for part in heat.values() for p in part["pairs"] for s in p["pair"])
    assert len(stations) == 140 and max(stations.values()) == 1
    assert not set(stations) & set(data.SITES["stations_of_earlier_studies"])
    assert not set(gauges) & set(data.SITES["stations_of_earlier_studies"])
    planned = data.jobs()
    national = sum(2 * len(p["pairs"]) for p in rivers.values() if p["source"] in ("uk_england", "france", "grdc"))
    assert len(planned) == len(data.BULK) + national + len(stations)
    gauge = "57e8d163-310e-4d4c-a0f2-86055cc91da0"
    assert f"/measures/{gauge}-flow-m-86400-m3s-qualified/readings.csv?" in planned[f"uk/{gauge}.csv"]
    assert planned["grdc/GRDC_6340350.csv.gz"].endswith("/timeseries/csv/grdc/GRDC_6340350.csv")
