"""Time split on the same pair definition. No future measurements enter features."""

from datetime import date
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from external import daily, SERIES
from train import paired_delta, scores, save, baselines
from bolt import load_base

END = date(2025, 1, 1)
GRID = (1.0, 10.0, 100.0, 1000.0)


def matrix(folder):
    rows = []
    records = {}
    for station in SERIES:
        dates, y = daily(
            (folder / (station + ".dly")).read_text(encoding="ascii"), station, END
        )
        labels = "".join("?" if np.isnan(v) else str(int(v)) for v in y)
        records[station] = dict(
            labels_sha256=hashlib.sha256(labels.encode()).hexdigest(),
            total=len(y) - 64,
            missing=0,
            unsupported=0,
        )
        for t in range(64, len(y)):
            x = y[t - 64 : t]
            if not np.isfinite(y[t]):
                records[station]["missing"] += 1
            elif np.isfinite(x).sum() < 32 or not np.isfinite(x[-8:]).any():
                records[station]["unsupported"] += 1
            else:
                d = dates[t]
                rows.append(
                    (
                        station == SERIES[1],
                        d.year,
                        d.month,
                        d.timetuple().tm_yday,
                        x,
                        y[t],
                    )
                )
    return records, tuple(map(np.asarray, zip(*rows)))


def context(site, day, x):
    phase = 2 * np.pi * day / 365.2425
    season = [
        np.ones_like(day),
        np.cos(phase),
        np.sin(phase),
        np.cos(2 * phase),
        np.sin(2 * phase),
    ]
    columns = season[1:] + [a * site for a in season]
    for lag in (1, 7, 30, 64):
        observed = np.isfinite(x[:, -lag:]).sum(1)
        columns.append((np.nansum(x[:, -lag:], 1) + 0.5) / (1 + observed))
        columns.append(observed / lag)
    return np.column_stack(columns)


def fit_ridge(a, y, tr, val, *, grid=GRID):
    mean = a[tr].mean(0)
    scale = np.maximum(0.01, a[tr].std(0))
    z = np.column_stack([np.ones(len(a)), (a - mean) / scale])
    xx = z[tr]
    yy = y[tr]
    risks = []
    weights = []
    for penalty in grid:

        def objective(w):
            f = xx @ w
            grad = xx.T @ (expit(f) - yy)
            grad[1:] += penalty * w[1:]
            return np.logaddexp(0, f).sum() - yy @ f + penalty / 2 * (
                w[1:] @ w[1:]
            ), grad

        model = minimize(
            objective,
            np.zeros(z.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 1000, "ftol": 1e-11},
        )
        if not model.success:
            raise RuntimeError(model.message)
        risks.append(float(np.mean((expit(z[val] @ model.x) - y[val]) ** 2)))
        weights.append(model.x)
    idx = int(np.argmin(risks))
    return expit(z @ weights[idx]), dict(
        mean=mean.tolist(),
        scale=scale.tolist(),
        weights=weights[idx].tolist(),
        penalty=grid[idx],
        validation=risks,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noaa", type=Path, required=True)
    parser.add_argument("--bolt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    records, (site, year, month, day, x, y) = matrix(args.noaa)
    tr = year < 2018
    val = (year >= 2018) & (year < 2020)
    test = year >= 2020
    climatology = np.zeros_like(y)
    for b in (True, False):
        for m in range(1, 13):
            group = (site == b) & (month == m)
            history = y[tr & group]
            if len(history) < 300:
                raise ValueError("Short local reference")
            climatology[group] = (history.sum() + 0.5) / (len(history) + 1)
    pred = dict(month=climatology, recent4=baselines(x, y[tr].mean())["recent4"])
    cov = context(site, day, x)
    with torch.no_grad():
        model = load_base(args.bolt)
        raw = torch.tensor(x, dtype=torch.float32)
        features = torch.cat(
            [model.encode(context=v)[0][:, -1, :] for v in raw.split(128)]
        ).numpy()
    fit = {}
    for name, a in [("local", cov), ("augmented", np.column_stack((cov, features)))]:
        pred[name], fit[name] = fit_ridge(a, y, tr, val)
    summary = {}
    for name, mask in [("train", tr), ("validation", val), ("test", test)]:
        res = dict(n=int(mask.sum()), positive=int(y[mask].sum()), models={})
        for key, p in pred.items():
            r = scores(y[mask], p[mask])
            if name == "test":
                r["brier_by_year"] = {
                    str(yr): float(np.mean((p[year == yr] - y[year == yr]) ** 2))
                    for yr in range(2020, 2025)
                }
                r["brier_by_site"] = {
                    s: float(
                        np.mean((p[mask & (site == b)] - y[mask & (site == b)]) ** 2)
                    )
                    for b, s in enumerate(SERIES)
                }
                for baseline in ("month", "local"):
                    r["versus_" + baseline] = paired_delta(
                        y[mask],
                        p[mask],
                        pred[baseline][mask],
                        (year[mask] - 2020) * 12 + month[mask],
                    )
            res["models"][key] = r
        print(
            name, res["n"], {k: round(m["brier"], 6) for k, m in res["models"].items()}
        )
        summary[name] = res
    save(args.out, dict(records=records, results=summary, fit=fit, penalties=GRID))


if __name__ == "__main__":
    main()
