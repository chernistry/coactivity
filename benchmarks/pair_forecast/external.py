"""Retrospective check on two public NOAA GHCN-Daily archives, no model updates."""

import argparse
import calendar
from datetime import date, timedelta
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coactivity.forecast import _probabilities, read_model
from bolt import load_adapter
from train import baselines, save, scores

SERIES = ("USW00094728", "USW00024233")
FIRST = date(2000, 1, 1)
ORIGIN = date(2010, 1, 1)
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


def observations(folder):
    rows = []
    counts = {}
    for station in SERIES:
        path = folder / (station + ".dly")
        dates, y = daily(path.read_text(encoding="ascii"), station)
        first = dates.index(ORIGIN)
        labels = "".join("?" if np.isnan(v) else str(int(v)) for v in y)
        counts[station] = dict(
            labels_sha256=hashlib.sha256(labels.encode()).hexdigest(),
            missing_target=0,
            abstain=0,
        )
        reference = {}
        for m in range(1, 13):
            prior = [
                v
                for day, v in zip(dates, y)
                if day < ORIGIN and day.month == m and np.isfinite(v)
            ]
            if len(prior) < 200:
                raise ValueError("Insufficient historical reference")
            reference[m] = (sum(prior) + 0.5) / (len(prior) + 1)
        for t in range(first, len(y)):
            x = y[t - 64 : t]
            if not np.isfinite(y[t]):
                counts[station]["missing_target"] += 1
            elif np.isfinite(x).sum() < 32 or not np.isfinite(x[-8:]).any():
                counts[station]["abstain"] += 1
            else:
                rows.append(
                    (x, y[t], reference[dates[t].month], station, dates[t].year)
                )
    return counts, tuple(map(np.asarray, zip(*rows)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--noaa", type=Path, required=True)
    parser.add_argument("--bolt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    counts, (x, y, ref, site, year) = observations(args.noaa)
    trained = args.weights
    pred = dict(
        month=ref,
        recent4=baselines(x, 0.5)["recent4"],
        linear=_probabilities(read_model(trained / "linear.json"), x),
        scratch=_probabilities(read_model(trained / "scratch.json"), x),
    )
    for name in ("probe", "tuned"):
        pred[name] = load_adapter(args.bolt, trained, name)(x)
    results = {}
    for key, mask in [("all", np.ones(len(x), dtype=bool))] + [
        (s, site == s) for s in SERIES
    ]:
        results[key] = dict(
            scored=int(mask.sum()), positive=int(y[mask].sum()), models={}
        )
        for name, prob in pred.items():
            r = scores(y[mask], prob[mask])
            r["brier_by_year"] = {
                str(z): float(
                    np.mean((prob[mask & (year == z)] - y[mask & (year == z)]) ** 2)
                )
                for z in range(2010, 2020)
            }
            results[key]["models"][name] = r
        print(
            key,
            results[key]["scored"],
            {
                name: round(model["brier"], 6)
                for name, model in results[key]["models"].items()
            },
        )
    save(
        args.out,
        dict(
            source="NOAA NCEI GHCN-Daily, TMAX >= 20 C and PRCP >= 1 mm on a reporting day",
            series=counts,
            results=results,
        ),
    )


if __name__ == "__main__":
    main()
