"""Retrospective transfer to eight fixed GHCN-Daily sites with local calibration.

Primary comparison: local minus frozen rare ECE and Brier score on 2020-2025.
The station archives may include corrections unavailable at prediction time.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from ghcn import daily, joint
from rare_metrics import metrics, paired
from rare_weather import ORIGIN, STOP, reference

STATIONS = (
    "USW00014732",
    "USW00014820",
    "USW00013994",
    "USW00012921",
    "USW00003822",
    "USW00013889",
    "USW00024089",
    "USW00023169",
)
AS_OF = "2020-01-01T00:00:00Z"


def cases(dates, y):
    """Keep resolved targets following supported, contiguous 64-day windows."""
    x = np.lib.stride_tricks.sliding_window_view(y[:-1], 64)
    seen = np.isfinite(x)
    eligible = (seen.sum(1) >= 32) & seen[:, -8:].any(1)
    target = y[64:]
    known = np.isfinite(target)
    month = np.array([d.month for d in dates[64:]])
    groups = np.array([12 * (d.year - ORIGIN.year) + d.month - 1 for d in dates[64:]])
    counts, data = {}, {}
    for split, mask in (("train", groups < 0), ("test", groups >= 0)):
        keep = mask & known & eligible
        if not keep.any():
            raise ValueError(f"No eligible {split} rows")
        counts[split] = dict(
            total=int(mask.sum()),
            missing_target=int((mask & ~known).sum()),
            abstain=int((mask & known & ~eligible).sum()),
            scored=int(keep.sum()),
            positive=int(target[keep].sum()),
        )
        data[split] = dict(
            x=x[keep], y=target[keep], month=month[keep], groups=groups[keep]
        )
    return counts, data


def predictions(train, x, month):
    """Fit one site's maps. Only test contexts and calendar enter prediction."""
    from coactivity.rare import _predict, fit_rare_calibration

    y = train["y"]
    months = train["month"]
    site_rate = float((y.sum() + 0.5) / (len(y) + 1))
    rates = reference(y, months)
    frozen = _predict(train["x"])
    mapping = fit_rare_calibration(frozen, y, as_of=AS_OF)
    rare = _predict(x)
    site = mapping.calibrate(rare)
    local = np.empty_like(rare)
    cells = {}
    for m in range(1, 13):
        tr = months == m
        if not tr.any():
            raise ValueError(f"No eligible training rows for calendar month {m}")
        # Retain months with zero events. They still have measured exposure.
        cells[str(m)] = dict(n=int(tr.sum()), positive=int(y[tr].sum()))
        mapping = fit_rare_calibration(
            frozen[tr], y[tr], as_of=AS_OF, prior_rate=site_rate
        )
        select = month == m
        if select.any():
            local[select] = mapping.calibrate(rare[select])
    return cells, dict(
        rare=rare,
        history=(np.nansum(x, axis=1) + 0.5) / (np.isfinite(x).sum(1) + 1),
        month=rates[month - 1],
        site=site,
        local=local,
    )


def compare(y, groups, pred, *, reliability):
    models = {}
    for name, p in pred.items():
        summary = metrics(y, p)
        if not reliability:
            summary.pop("reliability")
        models[name] = summary
    contrasts = {
        name: paired(y, pred["local"], p, groups)
        for name, p in pred.items()
        if name != "local"
    }
    return models, contrasts


def run(folder):
    records, by_site, paired_by_site = {}, {}, {}
    rows = []
    for site in STATIONS:
        raw = (folder / (site + ".dly")).read_bytes()
        dates, _, high, rain = daily(
            raw.decode("ascii"), site, STOP, return_channels=True
        )
        y = joint(high, rain)
        counts, data = cases(dates, y)
        test = data["test"]
        cells, pred = predictions(data["train"], test["x"], test["month"])
        labels = "".join("?" if np.isnan(v) else str(int(v)) for v in y)
        records[site] = dict(
            file_sha256=hashlib.sha256(raw).hexdigest(),
            labels_sha256=hashlib.sha256(labels.encode()).hexdigest(),
            counts=counts,
            training_months=cells,
        )
        by_site[site], paired_by_site[site] = compare(
            test["y"], test["groups"], pred, reliability=False
        )
        rows.append(dict(y=test["y"], groups=test["groups"], **pred))
    pooled = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    y = pooled.pop("y")
    groups = pooled.pop("groups")
    models, contrasts = compare(y, groups, pooled, reliability=True)
    return dict(
        source="NOAA NCEI GHCN-Daily, TMAX >= 25 C and PRCP >= 25 mm on a station reporting day",
        years=dict(train=[2000, 2019], test=[2020, 2025]),
        protocol=dict(
            retrospective=True,
            as_of=AS_OF,
            warmup_days=64,
            history_days=64,
            minimum_resolved=32,
            minimum_one_within_days=8,
            primary="local minus rare on held-out days, ECE and Brier",
            paired_brier="local minus baseline, calendar month pooled across sites",
            site_prior="Jeffreys-smoothed rate over eligible training days at the site",
            month="30 pseudo-days at the site prior",
            site="one calibration per site",
            local="one calibration per site and calendar month with the site prior",
        ),
        records=records,
        counts={
            split: {
                k: sum(r["counts"][split][k] for r in records.values()) for k in fields
            }
            for split, fields in counts.items()
        },
        models=models,
        primary={k: models["local"][k] - models["rare"][k] for k in ("ece", "brier")},
        paired=contrasts,
        by_site=by_site,
        paired_by_site=paired_by_site,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noaa", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.noaa)
    from train import save

    save(args.out, report)
    print(report["counts"], report["primary"])


if __name__ == "__main__":
    main()
