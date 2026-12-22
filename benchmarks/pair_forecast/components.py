"""Retrospective daily weather forecasts on a fixed, matched set of origins.

Predict TMAX >= 20 °C and PRCP >= 1 mm on the same station reporting day.
Only site and calendar are known on that day. All other features end yesterday.
Later corrections to historical archives cannot be detected here.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from external import daily
from local_fit import END, fit_ridge
from train import paired_delta, save, scores

STATIONS = ("USW00012839", "USW00023174", "USW00094846", "USW00014739")
GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0)
WIDTHS = (1, 7, 30, 64)


def _past(values):
    # Row zero predicts day index 64. The final measurement is never a feature.
    return np.lib.stride_tricks.sliding_window_view(values[:-1], 64)


def histories(y, high, rain):
    """Return feature blocks and a history-only eligibility mask for one site."""
    support = np.isfinite(_past(y))
    eligible = (support.sum(1) >= 32) & support[:, -8:].any(1)
    if np.any(rain < 0):
        raise ValueError("Unexpected negative precipitation")
    blocks = dict(joint={}, binary={}, magnitude={})
    for key, values, threshold in (
        ("joint", y, None),
        ("tmax", high, 20),
        ("prcp", rain, 1),
    ):
        data = _past(values)
        group = "joint" if threshold is None else "binary"
        for width in WIDTHS:
            past = data[:, -width:]
            seen = np.isfinite(past)
            count = seen.sum(1)
            hits = (
                np.nansum(past, axis=1)
                if threshold is None
                else (past >= threshold).sum(1)
            )
            blocks[group][f"{key}_rate_{width}"] = (hits + 0.5) / (count + 1)
            blocks[group][f"{key}_support_{width}"] = count / width
            if threshold is not None:
                # Channel support above distinguishes a zero value from a gap.
                v = np.log1p(past) if key == "prcp" else past
                name = "log1p_prcp_mm" if key == "prcp" else "tmax_c"
                blocks["magnitude"][f"{name}_mean_{width}"] = np.nansum(
                    v, axis=1
                ) / np.maximum(count, 1)
    return blocks, eligible


def _splits(year):
    return dict(
        train=year < 2018, validation=(year >= 2018) & (year < 2020), test=year >= 2020
    )


def matrix(folder, stations):
    records = {}
    rows = []
    for station in stations:
        raw = (folder / (station + ".dly")).read_bytes()
        dates, y, high, rain = daily(
            raw.decode("ascii"), station, END, return_channels=True
        )
        features, eligible = histories(y, high, rain)
        labels = "".join("?" if np.isnan(v) else str(int(v)) for v in y)
        y = y[64:]
        year = np.array([d.year for d in dates[64:]])
        known = np.isfinite(y)
        keep = known & eligible
        counts = {}
        for split, block in _splits(year).items():
            counts[split] = dict(
                total=int(block.sum()),
                missing_target=int((block & ~known).sum()),
                unsupported=int((block & known & ~eligible).sum()),
                scored=int((block & keep).sum()),
            )
            if not counts[split]["scored"]:
                raise ValueError(f"Missing eligible {split} rows for {station}")
        records[station] = dict(
            file_sha256=hashlib.sha256(raw).hexdigest(),
            labels_sha256=hashlib.sha256(labels.encode()).hexdigest(),
            counts=counts,
        )
        columns = dict(
            site=np.full(len(y), station),
            year=year,
            month=np.array([d.month for d in dates[64:]]),
            day=np.array([d.timetuple().tm_yday for d in dates[64:]]),
            y=y,
        )
        for block in features.values():
            columns.update(block)
        rows.append({k: v[keep] for k, v in columns.items()})
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return records, data, {k: list(v) for k, v in features.items()}


def fit(data, blocks, stations):
    """Use only training outcomes for estimates and validation for selection."""
    split = _splits(data["year"])
    tr, val = split["train"], split["validation"]
    y = data["y"]
    phase = 2 * np.pi * data["day"] / 365.2425
    columns = {}
    month_rate = np.zeros_like(y, dtype=float)
    for station in stations:
        site = data["site"] == station
        for m in range(1, 13):
            group = site & (data["month"] == m)
            history = y[tr & group]
            if not len(history):
                raise ValueError(f"No training reference for {station} month {m}")
            month_rate[group] = (history.sum() + 0.5) / (len(history) + 1)
        # All sites have their own penalized offset and two annual harmonics.
        columns[station] = site
        for k in (1, 2):
            columns[f"{station}_cos{k}"] = site * np.cos(k * phase)
            columns[f"{station}_sin{k}"] = site * np.sin(k * phase)
    pred = dict(month=month_rate)
    fits = {}
    for method in ("joint", "binary", "magnitude"):
        columns.update({key: data[key] for key in blocks[method]})
        a = np.column_stack(list(columns.values()))
        pred[method], info = fit_ridge(a, y, tr, val, grid=GRID)
        fits[method] = dict(columns=list(columns), **info)
    pred = {k: np.clip(p, 1e-7, 1 - 1e-7) for k, p in pred.items()}
    selected = min(pred, key=lambda k: float(np.mean((y[val] - pred[k][val]) ** 2)))
    return pred, fits, selected


def run(folder, stations=STATIONS):
    records, data, blocks = matrix(folder, stations)
    pred, fits, selected = fit(data, blocks, stations)
    y = data["y"]
    results = {}
    for split, mask in _splits(data["year"]).items():
        models = {}
        for name, p in pred.items():
            summary = scores(y[mask], p[mask])
            if split == "test":
                # Resample whole calendar months with all sites kept together.
                group = 12 * (data["year"][mask] - 2020) + data["month"][mask]
                for reference in ("month", "joint"):
                    summary["versus_" + reference] = paired_delta(
                        y[mask], p[mask], pred[reference][mask], group
                    )
                summary["by_site"] = {}
                for station in stations:
                    site = mask & (data["site"] == station)
                    summary["by_site"][station] = dict(
                        n=int(site.sum()),
                        positive=int(y[site].sum()),
                        **scores(y[site], p[site]),
                    )
            models[name] = summary
        results[split] = dict(
            n=int(mask.sum()), positive=int(y[mask].sum()), models=models
        )
    return dict(
        source="NOAA GHCN-Daily, joint TMAX >= 20 C and PRCP >= 1 mm on a station reporting day",
        years=dict(train=[2000, 2017], validation=[2018, 2019], test=[2020, 2024]),
        bootstrap=dict(unit="calendar month across sites", draws=2000, seed=3201),
        widths=WIDTHS,
        penalties=GRID,
        records=records,
        fit=fits,
        selected_on_validation=selected,
        results=results,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noaa", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.noaa)
    save(args.out, report)
    print("Selected by validation", report["selected_on_validation"])
    for split, result in report["results"].items():
        print(
            split,
            result["n"],
            {k: round(v["brier"], 6) for k, v in result["models"].items()},
        )


if __name__ == "__main__":
    main()
