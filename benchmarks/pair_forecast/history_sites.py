"""Choose unused public series from catalogs, before any outcome is counted.

A salted hash of the identifier orders the candidates. The only screens are
location, distance and the share of days on which both measurements exist. The
report holds no event count, rate or threshold, so the choice of series cannot
depend on the outcomes that are scored later.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

import numpy as np

import usgs_daily

SALT = "coactivity-history-study-1"
FIRST, WARM, SPLIT, STOP = (
    date(2000, 1, 1),
    date(2009, 10, 28),
    date(2020, 1, 1),
    date(2026, 1, 1),
)
SHARE = 0.9  # both measurements present, separately before and after SPLIT
NOAA = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
USGS = "https://waterservices.usgs.gov/nwis/dv/?format=rdb&parameterCd=00060&statCd=00003"
# Daily values come from api.waterdata.usgs.gov. "legacy" selects the service
# above until it is shut down on 22 February 2027.
DAILY_API = os.environ.get("COACTIVITY_USGS_API", "ogc")
GAUGES = (
    "https://waterservices.usgs.gov/nwis/site/?format=rdb&siteType=ST"
    "&parameterCd=00060&hasDataTypeCd=dv&siteStatus=active"
)
LISTINGS = {
    "series": "&seriesCatalogOutput=true&outputDataTypeCd=dv",
    "sites": "&siteOutput=expanded",
}

# Every station scored by an earlier study in this repository.
PRIOR = (
    "USW00003822 USW00003927 USW00012839 USW00012842 USW00012921 USW00012960 "
    "USW00013722 USW00013743 USW00013874 USW00013889 USW00013967 USW00013994 "
    "USW00014732 USW00014739 USW00014820 USW00014839 USW00014922 USW00014933 "
    "USW00023169 USW00023174 USW00023183 USW00023234 USW00024089 USW00024229 "
    "USW00024233 USW00094728 USW00094846 USW00094847"
).split()
EUROPE = "AU BE DA EI EZ FR GM HR HU IT LO LU NL PL PO RO SI SP SZ UK".split()
STRATA = {
    "united_states": dict(prefix=("USW",), lat=(25, 49), lon=(-125, -66), country=12),
    "australia": dict(prefix=("ASN",), lat=(-44, -10), lon=(112, 154), country=12),
    "europe": dict(prefix=tuple(EUROPE), lat=(36, 55), lon=(-11, 30), country=3),
    "canada": dict(prefix=("CA",), lat=(42, 52), lon=(-125, -52), country=12),
}
QUOTA, APART_KM, HIGHEST_M = 12, 150, 1000
REGIONS = [f"{k:02d}" for k in range(1, 19)]  # two-digit US hydrologic regions
AREA_SQ_MI, PAIR_KM, DEV_KM = (50, 5000), 150, 100


def order(ids):
    return sorted(ids, key=lambda s: hashlib.sha256(f"{SALT}|{s}".encode()).digest())


def distance(a, b):
    """Great-circle distance in km between (lat, lon) pairs in degrees."""
    (p, u), (q, v) = np.radians(a), np.radians(b)
    h = np.sin((q - p) / 2) ** 2 + np.cos(p) * np.cos(q) * np.sin((v - u) / 2) ** 2
    return float(12742 * np.arcsin(np.sqrt(h)))


def download(url, path):
    """Keep an existing file. Return its bytes, or None when the source has none."""
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=90) as reply:
                    raw = reply.read()
                break
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return None
                if attempt == 2:
                    raise
            except OSError:
                if attempt == 2:
                    raise
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path.read_bytes()


def fetch_catalogs(folder):
    """Download missing catalogs. They change daily, so the report has hashes."""
    for name in ("ghcnd-stations.txt", "ghcnd-inventory.txt"):
        download(NOAA + name, folder / "ghcn" / name)
    for region in REGIONS:
        for kind, query in LISTINGS.items():
            download(f"{GAUGES}&huc={region}{query}", folder / "usgs" / f"{kind}_{region}.rdb")


def weather_catalog(folder):
    place, span = {}, {}
    for line in (folder / "ghcnd-stations.txt").open(encoding="utf-8"):
        place[line[:11]] = (float(line[12:20]), float(line[21:30]), float(line[31:37]))
    for line in (folder / "ghcnd-inventory.txt").open(encoding="ascii"):
        if line[31:35] in ("TMAX", "PRCP"):
            first, last = int(line[36:40]), int(line[41:45])
            span.setdefault(line[:11], []).append(first <= 1999 and last >= 2026)
    ready = {s for s, v in span.items() if len(v) == 2 and all(v)}
    groups = {}
    for name, rule in STRATA.items():
        inside = [
            s
            for s in ready
            if s.startswith(rule["prefix"])
            and rule["lat"][0] <= place[s][0] <= rule["lat"][1]
            and rule["lon"][0] <= place[s][1] <= rule["lon"][1]
            and -100 < place[s][2] <= HIGHEST_M
        ]
        groups[name] = order(set(inside) - set(PRIOR))
    return place, groups


def weather_share(raw, station):
    """Share of days with both channels, before and after SPLIT. No labels."""
    from ghcn import daily

    dates, _, high, rain = daily(raw.decode("ascii"), station, STOP, return_channels=True)
    both = np.isfinite(high) & np.isfinite(rain)
    a, b = dates.index(WARM), dates.index(SPLIT)
    return [round(float(both[a:b].mean()), 4), round(float(both[b:].mean()), 4)]


def choose_weather(name, place, candidates, folder):
    chosen, log = [], []
    for s in candidates:
        if len(chosen) == QUOTA:
            break
        near = min(distance(place[s][:2], place[t][:2]) for t in [*PRIOR, *chosen])
        if near < APART_KM or sum(t[:2] == s[:2] for t in chosen) >= STRATA[name]["country"]:
            log.append(dict(station=s, status="near_or_country_full"))
            continue
        raw = download(f"{NOAA}all/{s}.dly", folder / f"{s}.dly")
        if raw is None:
            log.append(dict(station=s, status="no_file"))
            continue
        share = weather_share(raw, s)
        good = min(share) >= SHARE
        row = dict(station=s, status="chosen" if good else "incomplete", share=share)
        if good:
            chosen.append(s)
            row["file_sha256"] = hashlib.sha256(raw).hexdigest()
        log.append(row)
    if len(chosen) < QUOTA:
        raise ValueError(f"Only {len(chosen)} stations in {name}")
    return dict(candidates=len(candidates), chosen=chosen, log=log)


def table(path):
    lines = [
        row.split("\t")
        for row in path.read_text(encoding="utf-8").splitlines()
        if row and not row.startswith("#")
    ]
    return [dict(zip(lines[0], row)) for row in lines[2:]]


def river_catalog(folder, region):
    area = {r["site_no"]: r["drain_area_va"] for r in table(folder / f"sites_{region}.rdb")}
    series = {}
    for r in table(folder / f"series_{region}.rdb"):
        if (r["data_type_cd"], r["parm_cd"], r["stat_cd"]) == ("dv", "00060", "00003"):
            series.setdefault(r["site_no"], []).append(r)
    out = {}
    for site, rows in series.items():
        r = rows[0]
        if len(rows) > 1 or r["loc_web_ds"] or len(r["huc_cd"]) < 8 or not area.get(site):
            continue
        days = (date.fromisoformat(r["end_date"]) - date.fromisoformat(r["begin_date"])).days
        if (
            r["begin_date"] <= "1999-10-01"
            and r["end_date"] >= "2026-01-01"
            and int(r["count_nu"]) >= 0.97 * days
            and AREA_SQ_MI[0] <= float(area[site]) <= AREA_SQ_MI[1]
        ):
            where = float(r["dec_lat_va"]), float(r["dec_long_va"])
            out[site] = dict(where=where, basin=r["huc_cd"][:8])
    return out


def flow(raw, stop):
    """Daily mean flow on the calendar from FIRST. Text codes stay missing."""
    values = np.full((stop - FIRST).days, np.nan)
    column = None
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("#") or not line:
            continue
        row = line.split("\t")
        if row[0] == "agency_cd":
            names = [k for k, v in enumerate(row) if v.endswith("_00060_00003")]
            if len(names) != 1 or column is not None:
                raise ValueError("Expected one discharge series")
            column = names[0]
        elif row[0] == "USGS":
            k = (date.fromisoformat(row[2]) - FIRST).days
            try:
                values[k] = float(row[column])
            except ValueError:
                pass
    # The archive marks some unusable days with a negative sentinel.
    return np.where(values >= 0, values, np.nan)


def daily_file(site, path, stop):
    """Keep an existing file of either service. Return its bytes, or None without usable values."""
    end = date.fromordinal(stop.toordinal() - 1)
    if DAILY_API == "legacy":
        return download(f"{USGS}&sites={site}&startDT={FIRST}&endDT={end}", path)
    if DAILY_API != "ogc":
        raise ValueError("COACTIVITY_USGS_API must be ogc or legacy")
    if not path.exists():
        try:
            raw = usgs_daily.fetch(site, FIRST, end)
        except usgs_daily.NoSingleSeries as error:
            print(error, flush=True)
            return None  # nothing is stored, so a later run asks again
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path.read_bytes()


def river_share(pair, folder, stop):
    """Both gauges present in 2000-2009, 2010-2019 and, if allowed, 2020-2025."""
    flows = []
    for site in pair:
        raw = daily_file(site, folder / f"{site}.rdb", stop)
        if raw is None:
            return [0.0]
        try:
            flows.append(flow(raw, stop))
        except (TypeError, ValueError):
            return [0.0]
    both = np.isfinite(flows[0]) & np.isfinite(flows[1])
    edges = [(d - FIRST).days for d in (FIRST, date(2010, 1, 1), SPLIT, STOP) if d <= stop]
    return [round(float(both[a:b].mean()), 4) for a, b in zip(edges, edges[1:])]


def choose_rivers(region, catalog, folder):
    """One confirmatory pair, then one separate pair for development to 2019."""
    chosen, log = {}, []
    for site in order(catalog):
        if len(chosen) == 2:
            break
        here = catalog[site]
        near = sorted(
            (distance(here["where"], other["where"]), k)
            for k, other in catalog.items()
            if other["basin"] != here["basin"]
        )
        if not near or near[0][0] > PAIR_KM:
            log.append(dict(pair=[site], status="no_neighbour"))
            continue
        pair = [site, near[0][1]]
        role = "development" if "confirmation" in chosen else "confirmation"
        if role == "development":
            used = chosen["confirmation"]["pair"]
            gaps = [distance(catalog[a]["where"], catalog[b]["where"]) for a in used for b in pair]
            if min(gaps) < DEV_KM:
                log.append(dict(pair=pair, status="near_confirmation"))
                continue
        stop = SPLIT if role == "development" else STOP
        share = river_share(pair, folder / role, stop)
        good = min(share) >= SHARE
        row = dict(pair=pair, km=round(near[0][0], 1), status=role if good else "incomplete", share=share)
        if good:
            row["file_sha256"] = [
                hashlib.sha256((folder / role / f"{s}.rdb").read_bytes()).hexdigest() for s in pair
            ]
            chosen[role] = row
        log.append(row)
    return dict(candidates=len(catalog), chosen=chosen, log=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogs", type=Path, required=True)
    parser.add_argument("--weather", type=Path, required=True)
    parser.add_argument("--rivers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ghcn, usgs = args.catalogs / "ghcn", args.catalogs / "usgs"
    fetch_catalogs(args.catalogs)
    place, groups = weather_catalog(ghcn)
    with ThreadPoolExecutor(8) as pool:
        weather = dict(
            zip(groups, pool.map(lambda k: choose_weather(k, place, groups[k], args.weather), groups))
        )
        rivers = dict(
            zip(
                REGIONS,
                pool.map(lambda r: choose_rivers(r, river_catalog(usgs, r), args.rivers), REGIONS),
            )
        )
    files = [*sorted(ghcn.glob("ghcnd-*.txt")), *sorted(usgs.glob("*.rdb"))]
    report = dict(
        salt=SALT,
        rule=dict(
            minimum_share=SHARE,
            weather=dict(quota=QUOTA, km_apart=APART_KM, highest_m=HIGHEST_M, strata=STRATA),
            rivers=dict(area_sq_mi=AREA_SQ_MI, pair_km=PAIR_KM, development_km=DEV_KM),
        ),
        catalogs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        weather=weather,
        rivers=rivers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    for name, part in weather.items():
        print(name, part["candidates"], "tried", len(part["log"]), "chosen", len(part["chosen"]))
    for name, part in rivers.items():
        print(name, part["candidates"], "tried", len(part["log"]), sorted(part["chosen"]))


if __name__ == "__main__":
    main()
