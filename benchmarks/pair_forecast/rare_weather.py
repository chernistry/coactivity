"""Retrospective, offline GHCN-Daily check of frozen joint forecasts.

The input is an archive snapshot. Later corrections and historical availability
at the time of prediction cannot be reconstructed from these files.
"""

import argparse
from datetime import date
import hashlib
from pathlib import Path

import numpy as np

from external import daily
from train import save
from coactivity.boost import _predict as boosted
from coactivity.online import online_predictions

STATIONS = (
    "USW00014933",
    "USW00094847",
    "USW00013743",
    "USW00013967",
    "USW00014839",
    "USW00024229",
    "USW00023183",
    "USW00012842",
)
ORIGIN = date(2020, 1, 1)
STOP = date(2026, 1, 1)


def joint(high, rain):
    """One measured failure resolves the conjunction even if its peer is absent."""
    if np.any(rain < 0):
        raise ValueError("Unexpected negative precipitation")
    return np.where(
        (high < 25) | (rain < 25),
        0.0,
        np.where((high >= 25) & (rain >= 25), 1.0, np.nan),
    )


def reference(y, month):
    """Twelve month rates for one site, supplied only pre-2020 observations."""
    known = np.isfinite(y)
    if not known.any():
        raise ValueError("Missing historical site reference")
    site = (y[known].sum() + 0.5) / (known.sum() + 1)
    counts = np.bincount(month[known], minlength=13)[1:]
    hits = np.bincount(month[known], weights=y[known], minlength=13)[1:]
    return (hits + 30 * site) / (counts + 30)


def cases(dates, y):
    """Align all methods to the same resolved, supported reporting days."""
    first = dates.index(ORIGIN)
    month = np.array([d.month for d in dates])
    rates = reference(y[:first], month[:first])
    # Preserve missing days as elapsed bins. Window i ends before target i.
    x = np.lib.stride_tricks.sliding_window_view(y[first - 64 : -1], 64)
    seen = np.isfinite(x)
    eligible = (seen.sum(1) >= 32) & seen[:, -8:].any(1)
    target = y[first:]
    known = np.isfinite(target)
    keep = known & eligible
    if not keep.any():
        raise ValueError("No eligible test rows")
    groups = np.array(
        [12 * (d.year - ORIGIN.year) + d.month - 1 for d in dates[first:]]
    )
    counts = dict(
        total=len(target),
        missing_target=int((~known).sum()),
        abstain=int((known & ~eligible).sum()),
        scored=int(keep.sum()),
        positive=int(target[keep].sum()),
    )
    return counts, dict(
        x=x[keep],
        y=target[keep],
        month=rates[month[first:][keep] - 1],
        groups=groups[keep],
    )


def predictions(x, month):
    from coactivity.rare import _predict

    return dict(
        month=month,
        history=(np.nansum(x, axis=1) + 0.5) / (np.isfinite(x).sum(1) + 1),
        mixture=online_predictions(x)["mixture"],
        boosted=boosted(x),
        rare_uncalibrated=_predict(x, calibrated=False),
        rare=_predict(x),
    )


def run(folder):
    from rare_metrics import metrics, paired

    records = {}
    rows = []
    for site in STATIONS:
        raw = (folder / (site + ".dly")).read_bytes()
        dates, _, high, rain = daily(
            raw.decode("ascii"), site, STOP, return_channels=True
        )
        y = joint(high, rain)
        counts, data = cases(dates, y)
        labels = "".join("?" if np.isnan(v) else str(int(v)) for v in y)
        prior = y[: dates.index(ORIGIN)]
        records[site] = dict(
            file_sha256=hashlib.sha256(raw).hexdigest(),
            labels_sha256=hashlib.sha256(labels.encode()).hexdigest(),
            reference=dict(
                total=len(prior),
                resolved=int(np.isfinite(prior).sum()),
                positive=int(np.nansum(prior)),
            ),
            counts=counts,
        )
        rows.append(dict(site=np.full(len(data["y"]), site), **data))
    data = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    y = data["y"]
    pred = predictions(data["x"], data["month"])
    by_site = {}
    for site in STATIONS:
        mask = data["site"] == site
        by_site[site] = {}
        for name, p in pred.items():
            summary = metrics(y[mask], p[mask])
            summary.pop("reliability", None)
            by_site[site][name] = summary
    return dict(
        source="NOAA NCEI GHCN-Daily, TMAX >= 25 C and PRCP >= 25 mm on a station reporting day",
        years=dict(reference=[2000, 2019], test=[2020, 2025]),
        protocol=dict(
            retrospective=True,
            history_days=64,
            minimum_resolved=32,
            minimum_one_within_days=8,
            month_prior="30 pseudo-days at the site's Jeffreys-smoothed reference rate",
            paired_brier="rare minus baseline, calendar month pooled across sites",
        ),
        records=records,
        counts={k: sum(r["counts"][k] for r in records.values()) for k in counts},
        models={name: metrics(y, p) for name, p in pred.items()},
        by_site=by_site,
        paired={
            name: paired(y, pred["rare"], p, data["groups"])
            for name, p in pred.items()
            if name != "rare"
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noaa", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.noaa)
    save(args.out, report)
    print(
        report["counts"], {k: round(v["brier"], 8) for k, v in report["models"].items()}
    )


if __name__ == "__main__":
    main()
