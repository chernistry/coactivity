"""Daily mean discharge from the api.waterdata.usgs.gov daily-values collection.

The result is written in the tab-separated layout of the older service, so the
study readers take files of either origin. The bytes differ between services
and downloads; compare values or label digests, not file digests.
An API key in API_USGS_PAT raises the request limit and is optional.
"""

import http.client
import json
import os
import time
import urllib.error
from urllib.parse import urlencode
import urllib.request

HOST = "https://api.waterdata.usgs.gov/"
ITEMS = HOST + "ogcapi/v1/collections/daily/items"
PARAMETER, STATISTIC = "00060", "00003"
ATTEMPTS, LONGEST_WAIT = 5, 120  # tries per page, seconds between two of them
BUSY = (429, 500, 502, 503, 504)
STATUS = {"Approved": "A", "Provisional": "P"}


class NoSingleSeries(ValueError):
    """The gauge has no daily discharge values, or more than one series of them."""


def url(site, start, end):
    query = dict(
        f="json",
        monitoring_location_id=f"USGS-{site}",
        parameter_code=PARAMETER,
        statistic_id=STATISTIC,
        time=f"{start}/{end}",
        limit=50000,
        skipGeometry="true",
    )
    return f"{ITEMS}?{urlencode(query)}"


def pause(attempt, error, sleep):
    """Wait before the next try: as long as the server asks, else 1, 2, 4, ... seconds."""
    asked = (getattr(error, "headers", None) or {}).get("Retry-After", "")
    sleep(min(int(asked) if asked.isdigit() else 2**attempt, LONGEST_WAIT))


def get(address, sleep=time.sleep):
    """The parsed response. Repeat a busy or broken reply, not a refused request."""
    headers = {"User-Agent": "python-urllib"}
    if os.environ.get("API_USGS_PAT") and address.startswith(HOST):
        headers["X-Api-Key"] = os.environ["API_USGS_PAT"]
    request = urllib.request.Request(address, headers=headers)
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=90) as reply:
                return json.loads(reply.read())
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as error:
            refused = isinstance(error, urllib.error.HTTPError) and error.code not in BUSY
            if refused or attempt == ATTEMPTS - 1:
                raise
            pause(attempt, error, sleep)


def as_rdb(site, days):
    """Rows by ISO date: (value or None, code). None leaves the day without a number."""
    column = f"api_{PARAMETER}_{STATISTIC}"
    lines = [
        f"# converted from {ITEMS}",
        "\t".join(("agency_cd", "site_no", "datetime", column, column + "_cd")),
        "5s\t15s\t20d\t14n\t10s",
    ]
    lines += [
        "\t".join(("USGS", site, day, "" if value is None else value, code))
        for day, (value, code) in sorted(days.items())
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def code(row):
    """Approval as in the older files, A or P, then the qualifiers as the service names them."""
    status = row.get("approval_status") or ""
    return ":".join((STATUS.get(status, status), *(row.get("qualifier") or ())))


def fetch(site, start, end, get=get):
    """One gauge from start to end inclusive, following every result page."""
    address, days, series = url(site, start, end), {}, set()
    while address:
        body = get(address)
        for feature in body["features"]:
            row = feature["properties"]
            if (row["monitoring_location_id"], row["parameter_code"], row["statistic_id"]) != (
                f"USGS-{site}",
                PARAMETER,
                STATISTIC,
            ):
                raise ValueError("Unexpected daily value")
            series.add(row["time_series_id"])
            if len(series) > 1 or row["time"] in days:
                raise NoSingleSeries(f"{site} has more than one discharge series")
            days[row["time"]] = row["value"], code(row)
        address = next((link["href"] for link in body["links"] if link["rel"] == "next"), None)
    if not days:
        raise NoSingleSeries(f"{site} has no daily discharge values")
    return as_rdb(site, days)
