"""GHCN-Daily station files and their joint events, without training dependencies."""

import calendar
from datetime import date, timedelta

import numpy as np

FIRST = date(2000, 1, 1)
STOP = date(2020, 1, 1)


def daily(raw, station, stop=STOP, *, return_channels=False):
    """Optionally return aligned quality-screened TMAX (°C) and PRCP (mm)."""
    records = {}
    for row in raw.splitlines():
        if len(row) != 269 or row[:11] != station:
            raise ValueError("Unexpected daily file format")
        y, m, field = int(row[11:15]), int(row[15:17]), row[17:21]
        if not (2000 <= y <= stop.year and field in {"TMAX", "PRCP"}):
            continue
        if date(y, m, 1) >= stop:
            continue
        for n in range(calendar.monthrange(y, m)[1]):
            k = 21 + 8 * n
            val = int(row[k : k + 5])
            flag, quality = row[k + 5 : k + 7]
            i = (date(y, m, n + 1), field)
            if i in records:
                raise ValueError("Duplicate daily reading")
            # Only ordinary readings and precipitation traces (below 1 mm)
            # are supported in these two station archives.
            allowed = flag == " " or (field == "PRCP" and flag == "T" and val == 0)
            if val == -9999 or quality != " " or not allowed:
                records[i] = None
            else:
                records[i] = val
    dates = [FIRST + timedelta(days=k) for k in range((stop - FIRST).days)]
    targets = []
    for day in dates:
        high = records.get((day, "TMAX"))
        rain = records.get((day, "PRCP"))
        if (high is not None and high < 200) or (rain is not None and rain < 10):
            targets.append(0.0)
        elif high is not None and rain is not None:
            targets.append(1.0)
        else:
            targets.append(np.nan)
    if return_channels:

        def channel(field):
            values = [records.get((day, field)) for day in dates]
            return np.asarray(values, dtype=float) / 10

        return dates, np.asarray(targets), channel("TMAX"), channel("PRCP")
    return dates, np.asarray(targets)


def joint(high, rain):
    """One measured failure resolves the conjunction even if its peer is absent."""
    if np.any(rain < 0):
        raise ValueError("Unexpected negative precipitation")
    return np.where(
        (high < 25) | (rain < 25),
        0.0,
        np.where((high >= 25) & (rain >= 25), 1.0, np.nan),
    )
