"""Download and read the daily values of the stations in research/fresh-river-sites.json.

    python benchmarks/fresh_rivers/river_data.py DATA

Writes raw files and downloads.json with their hashes. A second run asks again only
for missing files. A server that refuses a request or is still busy at the last try
gets no more in this run. Expect about 5 GB. The terms of each source are listed in
research/fresh-rivers.md.
"""

import argparse
import calendar
import csv
import gzip
import hashlib
import io
import json
import math
import threading
import time
import urllib.error
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np

import remote_zip
from remote_zip import get

HERE = Path(__file__).resolve().parent
SITE_FILE = HERE.parents[1] / "research/fresh-river-sites.json"
SITES = json.loads(SITE_FILE.read_text(encoding="utf-8"))
FIRST, STOP = date(1990, 1, 1), date(2026, 1, 1)
SIZE = (STOP - FIRST).days
EA_COLUMNS = {"date", "value", "quality", "completeness"}
EA = ("https://environment.data.gov.uk/hydrology/id/measures/{}/readings.csv"
      "?mineq-date=1990-01-01&maxeq-date=2024-12-31&_limit=100000")
HUBEAU = ("https://hubeau.eaufrance.fr/api/v2/hydrometrie/obs_elab?code_entite={}&grandeur_hydro_elab=QmnJ"
          "&date_debut_obs_elab=1990-01-01&date_fin_obs_elab=2025-12-31&size=20000")
ZEN = "https://zenodo.org/api/records/{}/files/{}/content"
BULK = {
    "au/03_streamflow.zip": ZEN.format(14289037, "03_streamflow.zip"),
    "br/03_CAMELS_BR_streamflow_selected_catchments.zip":
        ZEN.format(15025488, "03_CAMELS_BR_streamflow_selected_catchments.zip"),
}
GHCN = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/{}.dly"
# requests in flight per source; the Environment Agency asks for one
AT_ONCE = dict(uk=1, fr=4, grdc=3, ghcn=4, au=1, br=1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs():
    """File name -> address, for every file the site lists need."""
    out = dict(BULK)
    for name, part in SITES["rivers"].items():
        for s in (s for pair in part["pairs"] for s in pair["pair"]):
            if part["source"] == "uk_england":
                out[f"uk/{s}.csv"] = EA.format(SITES["ea_measures"][s])
            elif part["source"] == "france":
                out[f"fr/{s}.json"] = HUBEAU.format(s)
            elif part["source"] == "grdc":
                out[f"grdc/{s}.csv.gz"] = f"{remote_zip.URL}#{remote_zip.ROOT}timeseries/csv/grdc/{s}.csv"
    for stratum in SITES["heat"].values():
        for s in (s for pair in stratum["pairs"] for s in pair["pair"]):
            out[f"ghcn/{s}.dly"] = GHCN.format(s)
    return out


def fetch(name, url):
    if name.startswith("grdc/"):
        # header offset, compressed size, size, method and CRC-32 of the archive member
        entry = SITES["grdc_members"][name[5:-7]]
        return remote_zip.as_gzip(entry, remote_zip.member(entry)[0])
    if not name.startswith("fr/"):
        return get(url)
    rows, page = [], url
    while page:
        try:
            body = json.loads(get(page))
        except urllib.error.HTTPError as exc:
            if page == url:
                raise
            raise RuntimeError(f"a later page failed: {exc}") from exc  # never "absent at the source"
        rows += body["data"]
        page = body.get("next")
    return json.dumps(rows).encode()


def download(root):
    root.mkdir(parents=True, exist_ok=True)
    log = root / "downloads.json"
    done = json.loads(log.read_text()) if log.exists() else {}
    lock = threading.Lock()
    remote_zip.NOT_BEFORE.clear()

    def store(name, url):
        path = root / name
        if path.exists() and "sha256" in done.get(name, {}):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            body = fetch(name, url)
            path.write_bytes(body)
            entry = dict(url=url, sha256=hashlib.sha256(body).hexdigest(), bytes=len(body), fetched=time.strftime("%F"))
        except remote_zip.NotSent:
            return
        except Exception as exc:
            # 404 means that the source has no such file; every other error stops the scoring
            entry = dict(url=url, error=repr(exc), status=getattr(exc, "code", None))
        with lock:
            done[name] = entry
            log.write_text(json.dumps(done, indent=1))
        time.sleep(0.2)

    pools = {source: ThreadPoolExecutor(n) for source, n in AT_ONCE.items()}
    try:
        for job in [pools[name.split("/")[0]].submit(store, name, url) for name, url in jobs().items()]:
            job.result()
    finally:  # after Ctrl-C only the requests in progress go on
        for pool in pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
    errors = {k: v["error"] for k, v in done.items() if "error" in v}
    print("files", len(done), "errors", len(errors), json.dumps(errors, indent=1))
    closed = sorted(server for server, until in remote_zip.NOT_BEFORE.items() if until == math.inf)
    if closed:
        print("no more requests were sent to:", *closed)


def blank():
    return np.full(SIZE, np.nan)


def put(out, day, value):
    k = (date.fromisoformat(day[:10]) - FIRST).days
    if 0 <= k < SIZE and value >= 0:
        out[k] = value


def read_uk(path):
    rows = csv.DictReader(io.StringIO(path.read_text()))
    if not EA_COLUMNS <= set(rows.fieldnames or ()):
        raise ValueError(f"unexpected columns: {path.name}: {rows.fieldnames}")
    out = blank()
    for r in rows:
        if r["value"] and r["quality"] not in ("Suspect", "Missing") and r["completeness"] != "Incomplete":
            put(out, r["date"], float(r["value"]))
    return out


def read_fr(path):
    """The service repeats each day per instrument; only the row of the site itself is the site's series."""
    out, seen = blank(), set()
    for r in json.loads(path.read_text()):
        if r["code_station"] is not None:
            continue
        if r["date_obs_elab"] in seen:
            raise ValueError(f"two site rows on one day: {path.name}")
        seen.add(r["date_obs_elab"])
        # 12 = "Douteuse" in the Sandre nomenclature 515
        if r["resultat_obs_elab"] is not None and r["code_qualification"] != 12:
            put(out, r["date_obs_elab"], float(r["resultat_obs_elab"]))
    return out


def read_au(path, sites):
    """Values as published without infilling; quality codes differ by state and are not used."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if Path(n).name == "streamflow_MLd.csv"]
        if len(names) != 1:
            raise ValueError(f"streamflow_MLd.csv found {len(names)} times")
        rows = csv.DictReader(io.TextIOWrapper(z.open(names[0]), "utf-8-sig"))
        absent = {"year", "month", "day", *sites} - set(rows.fieldnames or ())
        if absent:
            raise ValueError(f"columns absent: {sorted(absent)}")
        out = {s: blank() for s in sites}
        for r in rows:
            day = f"{int(r['year']):04d}-{int(r['month']):02d}-{int(r['day']):02d}"
            for s in sites:
                if r[s] not in ("", "NA", "NaN", "nan"):
                    put(out[s], day, float(r[s]))
    return out


def read_br(path, sites):
    """`qual_flag` 3 marks a doubtful value (CAMELS-BR readme)."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for s in sites:
            out[s] = blank()
            names = [n for n in z.namelist() if Path(n).name.startswith(f"{s}_")]
            if len(names) != 1:
                raise ValueError(f"gauge {s}: {len(names)} files")
            lines = z.read(names[0]).decode().replace(",", " ").split("\n")
            head = lines[0].split()
            value, flag = head.index("streamflow_m3s"), head.index("qual_flag")
            for line in lines[1:]:
                f = line.split()
                if not f:
                    continue
                if len(f) != len(head):
                    raise ValueError(f"gauge {s}: {len(f)} fields instead of {len(head)}")
                if f[value].lower() not in ("nan", "na") and f[flag] not in ("3", "3.0"):
                    put(out[s], f"{int(f[0]):04d}-{int(f[1]):02d}-{int(f[2]):02d}", float(f[value]))
    return out


def read_grdc(path):
    """GRDC-Caravan member: `date` and `streamflow` (mm per day; a rank threshold does not need units).

    Empty, not a number or negative = missing.
    """
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if not {"date", "streamflow"} <= set(rows.fieldnames or ()):
            raise ValueError(f"unexpected columns: {path.name}: {rows.fieldnames}")
        out, seen = blank(), set()
        for r in rows:
            if r["date"] in seen:
                raise ValueError(f"two rows on one day: {path.name}")
            seen.add(r["date"])
            if r["streamflow"] is None:
                raise ValueError(f"short row: {path.name}")
            if r["streamflow"]:
                put(out, r["date"], float(r["streamflow"]))
    return out


def read_heat(path, station):
    """TMAX in degrees Celsius. A value with a measurement or quality flag is missing."""
    out = blank()
    for row in path.read_text(encoding="ascii").splitlines():
        if len(row) != 269 or row[:11] != station:
            raise ValueError(f"unexpected format: {path.name}")
        year, month = int(row[11:15]), int(row[15:17])
        if row[17:21] != "TMAX" or not FIRST.year <= year < STOP.year:
            continue
        for day in range(calendar.monthrange(year, month)[1]):
            field = row[21 + 8 * day : 29 + 8 * day]
            if field[:5] != "-9999" and field[5:7] == "  ":
                out[(date(year, month, day + 1) - FIRST).days] = int(field[:5]) / 10
    return out


def check_downloads(data, planned):
    """Every planned file is here with its recorded hash, or the server answered that it does not exist."""
    log = json.loads((data / "downloads.json").read_text())
    absent = set()
    for name in planned:
        entry = log.get(name)
        if entry is None:
            raise ValueError(f"not downloaded: {name}")
        if entry.get("status") == 404 and name not in BULK and not name.startswith("grdc/"):
            absent.add(name)
        elif "error" in entry:
            raise ValueError(f"download failed: {name}: {entry['error']}")
        elif digest(data / name) != entry["sha256"]:
            raise ValueError(f"file differs from its recorded hash: {name}")
    return absent


def load(data):
    """Returns (river groups, heat groups, names of files that do not exist at the source)."""
    absent = check_downloads(data, jobs())

    def one(name, reader, *args):
        return blank() if name in absent else reader(data / name, *args)

    rivers = {}
    for country, part in SITES["rivers"].items():
        ids = [s for p in part["pairs"] for s in p["pair"]]
        if part["source"] == "grdc":
            flows = {s: read_grdc(data / f"grdc/{s}.csv.gz") for s in ids}
        elif country == "australia":
            flows = read_au(data / "au/03_streamflow.zip", ids)
        elif country == "brazil":
            flows = read_br(data / "br/03_CAMELS_BR_streamflow_selected_catchments.zip", ids)
        elif country == "uk_england":
            flows = {s: one(f"uk/{s}.csv", read_uk) for s in ids}
        elif country == "france":
            flows = {s: one(f"fr/{s}.json", read_fr) for s in ids}
        else:
            raise ValueError(f"no reader for {country}")
        rivers[country] = dict(pairs={"-".join(p["pair"]): tuple(flows[s] for s in p["pair"]) for p in part["pairs"]},
                               region={"-".join(p["pair"]): p["region"] for p in part["pairs"]})
    heat = {}
    for stratum, part in SITES["heat"].items():
        heat[stratum] = dict(pairs={"-".join(p["pair"]): tuple(one(f"ghcn/{s}.dly", read_heat, s) for s in p["pair"]) for p in part["pairs"]},
                             region={"-".join(p["pair"]): p["region"] for p in part["pairs"]})
    return rivers, heat, sorted(absent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, help="folder for the raw files")
    download(parser.parse_args().data)
