"""Daily mean discharge from the api.waterdata.usgs.gov daily-values collection.

The result is written in the tab-separated layout of the older service, so the
study readers take files of either origin. The bytes differ between services
and downloads; compare values or label digests, not file digests.
An API key in API_USGS_PAT raises the request limit and is optional.
"""

import json
import os
from urllib.parse import urlencode
import urllib.request

ITEMS = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items"
PARAMETER, STATISTIC = "00060", "00003"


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


def get(address):
    headers = {"User-Agent": "python-urllib"}
    if os.environ.get("API_USGS_PAT"):
        headers["X-Api-Key"] = os.environ["API_USGS_PAT"]
    for attempt in range(3):
        try:
            request = urllib.request.Request(address, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as reply:
                return json.loads(reply.read())
        except OSError:
            if attempt == 2:
                raise


def as_rdb(site, values):
    """Values by ISO date. None, an absent value, leaves the day without a number."""
    column = f"api_{PARAMETER}_{STATISTIC}"
    lines = [
        f"# converted from {ITEMS}",
        "\t".join(("agency_cd", "site_no", "datetime", column, column + "_cd")),
        "5s\t15s\t20d\t14n\t10s",
    ]
    lines += [
        "\t".join(("USGS", site, day, "" if value is None else value, ""))
        for day, value in sorted(values.items())
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def fetch(site, start, end, get=get):
    """One gauge from start to end inclusive, following every result page."""
    address, values, series = url(site, start, end), {}, set()
    while address:
        body = get(address)
        for feature in body["features"]:
            row = feature["properties"]
            if (row["monitoring_location_id"], row["parameter_code"], row["statistic_id"]) != (
                f"USGS-{site}",
                PARAMETER,
                STATISTIC,
            ) or row["time"] in values:
                raise ValueError("Unexpected or repeated daily value")
            series.add(row["time_series_id"])
            values[row["time"]] = row["value"]
        address = next((link["href"] for link in body["links"] if link["rel"] == "next"), None)
    if len(series) > 1:
        raise ValueError("Expected one discharge series")
    return as_rdb(site, values)
