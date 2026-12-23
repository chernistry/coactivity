"""Daily panels of the onset feedback study, read from the public station archive."""

import csv
from datetime import date
import hashlib
import io
import zipfile

import numpy as np

ARCHIVE_SHA256 = "7b663279cb787dc85dc1b66c21e80086b22be135b1003c7f40644eae847c2cc7"
FIRST_TRAIN, LAST_TRAIN, FIRST_SCORED, LAST_SCORED = 1952, 1978, 1981, 2025
# A station takes part in a year if the year before has this many days with both measurements.
MIN_PRIOR_DAYS = 270


def digest(path):
    total = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            total.update(block)
    return total.hexdigest()


def in_panel(row, panel):
    """Region rule of one panel for one row of the archive's station table."""
    if row["country_code"] not in panel["countries"]:
        return False
    south, north = panel["latitude"]
    west, east = panel["longitude"]
    return south <= float(row["latitude"]) < north and west <= float(row["longitude"]) < east


def check_stations(rows, spec):
    """Each panel must hold exactly the stations of its region that the exclusion rules leave."""
    excluded = {s for ids in spec["excluded"].values() for s in ids}
    excluded |= {r["station_id"] for r in rows if r["country_code"] in spec["excluded_countries"]}
    for key, panel in spec["panels"].items():
        left = sorted(r["station_id"] for r in rows if r["station_id"] not in excluded and in_panel(r, panel))
        if len(left) > spec["stations_per_panel"] or left != sorted(s["station_id"] for s in panel["stations"]):
            raise ValueError(f"{key}: the listed stations do not follow from the rules")


def prepare(frame, sites, rain_mm, tmax_c):
    """Station by day indicators of rain and heat. A missing or rejected value stays NaN."""
    import pandas as pd

    days = pd.date_range(date(FIRST_TRAIN - 2, 1, 1), date(LAST_SCORED, 12, 31), freq="D")
    x = frame[frame.station_id.isin(sites)].copy()
    x["date"] = pd.to_datetime(x.date, format="%Y-%m-%d")
    x = x[x.date.between(days[0], days[-1])]
    # Every copy of a repeated station date is dropped.
    repeated = x.duplicated(["station_id", "date"], keep=False)
    x = x.loc[~repeated].set_index(["station_id", "date"]).reindex(pd.MultiIndex.from_product([sites, days]))
    rain = x.prcp_mm.where(x.prcp_mm.between(0, 1000))
    heat = x.tmax_c.where(x.tmax_c.between(-80, 65))
    values = np.stack([rain, heat]).reshape(2, len(sites), len(days))
    levels = np.array([rain_mm, tmax_c])[:, None, None]
    flags = np.where(np.isfinite(values), values >= levels, np.nan).astype("float32")
    series = [v.tobytes() for v in flags.transpose(1, 0, 2) if np.isfinite(v).any()]
    if len(series) != len(set(series)):
        raise ValueError("two stations carry the same series")
    return flags.astype(float), days.to_numpy(dtype="datetime64[D]")


def read_panels(archive, spec):
    """{panel: (indicators [2, stations, days], dates)}."""
    import pandas as pd

    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError("unexpected archive")
    wanted = {s["station_id"] for p in spec["panels"].values() for s in p["stations"]}
    with zipfile.ZipFile(archive) as z:
        with z.open("stations.csv") as f:
            check_stations(list(csv.DictReader(io.TextIOWrapper(f, "utf-8"))), spec)
        with z.open("daily_observations.csv") as f:
            chunks = pd.read_csv(f, usecols=["station_id", "date", "tmax_c", "prcp_mm"], chunksize=250000)
            frame = pd.concat([v[v.station_id.isin(wanted)] for v in chunks], ignore_index=True)
    return {
        key: prepare(frame, [s["station_id"] for s in p["stations"]], p["rain_mm"], p["tmax_c"])
        for key, p in spec["panels"].items()
    }


def year_data(panel, year):
    """Stations with enough days in the prior year, from 64 days before it to the end of ``year``."""
    flags, dates = panel
    start = np.datetime64(f"{year - 1}-01-01")
    cut = np.datetime64(f"{year}-01-01")
    end = np.datetime64(f"{year + 1}-01-01")
    prior = flags[:, :, (dates >= start) & (dates < cut)]
    use = np.flatnonzero(np.isfinite(prior).all(0).sum(1) >= MIN_PRIOR_DAYS)
    block = flags[:, :, (dates >= start - np.timedelta64(64, "D")) & (dates < end)][:, use]
    if block.shape[2] != int((end - start) / np.timedelta64(1, "D")) + 64:
        raise ValueError("the panel does not cover the year and its history")
    return use, block
