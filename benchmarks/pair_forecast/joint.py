"""Prospective split plan on retrospective public records, with no test refits."""

import argparse
from datetime import date
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import torch

from components import histories, GRID
from external import daily
from local_fit import fit_ridge
from neural import fit_net
from train import paired_delta, save, scores

SITES = (
    "USW00012960",
    "USW00014922",
    "USW00023234",
    "USW00013874",
    "USW00003927",
    "USW00013722",
)
SPLITS = dict(
    train=(2000, 2015),
    checkpoint=(2016, 2017),
    blend=(2018, 2019),
    selection=(2020, 2021),
    test=(2022, 2025),
)


def sequence(high, rain):
    """Sixteen completed days, with separate masks and capped ages per channel."""
    fields = []
    for v, cutoff in ((high, 20), (rain, 1)):
        x = np.lib.stride_tricks.sliding_window_view(v[:-1], 16)[48:]
        mask = np.isfinite(x)
        t = np.arange(16)
        since = t - np.maximum.accumulate(np.where(mask, t, -1), axis=1)
        values = (x - 20) / 15 if cutoff == 20 else np.log1p(x) / 3
        fields.extend([np.where(mask, values, 0), x >= cutoff, mask, since / 16])
    return np.stack(fields, axis=-1)


def collect(folder):
    arrays = []
    counts = {}
    for i, site in enumerate(SITES):
        raw = (folder / f"{site}.dly").read_bytes()
        dates, joint, high, rain = daily(
            raw.decode("ascii"), site, date(2026, 1, 1), return_channels=True
        )
        blocks, ok = histories(joint, high, rain)
        year, month, day = np.array(
            [(d.year, d.month, d.timetuple().tm_yday) for d in dates[64:]]
        ).T
        known = np.isfinite(high[64:]) & np.isfinite(rain[64:])
        keep = known & ok
        roles = {k: (year >= a) & (year <= b) for k, (a, b) in SPLITS.items()}
        counts[site] = dict(
            archive_sha256=hashlib.sha256(raw).hexdigest(),
            splits={
                k: dict(
                    total=int(m.sum()),
                    unknown=int((m & ~known).sum()),
                    unsupported=int((m & known & ~ok).sum()),
                    scored=int((m & keep).sum()),
                )
                for k, m in roles.items()
            },
        )
        phase = 2 * np.pi * day / 365.2425
        cyc = np.column_stack(
            [
                np.ones(len(year)),
                np.cos(phase),
                np.sin(phase),
                np.cos(phase * 2),
                np.sin(phase * 2),
            ]
        )
        calendar = np.zeros((len(year), len(SITES) * 5))
        calendar[:, 5 * i : 5 * i + 5] = cyc
        context = np.column_stack(
            [calendar, *(v for block in blocks.values() for v in block.values())]
        )
        y = 2 * (high[64:] >= 20) + (rain[64:] >= 1)
        row = (sequence(high, rain), context, y, year, month, np.full(len(year), i))
        arrays.append(tuple(v[keep] for v in row))
    return counts, tuple(np.concatenate(v) for v in zip(*arrays))


def product(a, b):
    return np.column_stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b])


def prior(y, site, month, train):
    out = np.zeros((len(y), 4))
    for i in np.unique(site):
        for m in range(1, 13):
            mask = (site == i) & (month == m)
            rows = y[mask & train]
            if not len(rows):
                raise ValueError("Missing calendar reference")
            out[mask] = (np.bincount(rows, minlength=4) + 0.5) / (len(rows) + 2)
    return out


def blend(q, y, mask):
    """Choose one nonnegative weight vector for all four probabilities."""
    z = q[mask, :, 3]
    target = (y[mask] == 3).astype(float)

    def loss(w):
        err = z @ w - target
        return np.mean(err**2), 2 * z.T @ err / len(err)

    n = z.shape[1]
    result = minimize(
        loss,
        np.full(n, 1 / n),
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=dict(type="eq", fun=lambda w: w.sum() - 1),
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(result.message)
    w = np.clip(result.x, 0, 1)
    w /= w.sum()
    return np.einsum("ijk,j->ik", q, w), w.tolist()


def fit(data):
    seq, ctx, y, year, month, site = data
    roles = {k: (year >= a) & (year <= b) for k, (a, b) in SPLITS.items()}
    if not all(m.any() for m in roles.values()) or not np.all(sum(roles.values()) == 1):
        raise ValueError("Missing or overlapping split")
    train, val = roles["train"], roles["checkpoint"]
    if not np.array_equal(np.unique(y[train]), np.arange(4)):
        raise ValueError("All four categories required in training")
    mean = ctx[train].mean(0)
    scale = np.maximum(ctx[train].std(0), 0.01)
    x = ((ctx - mean) / scale).clip(-8, 8)

    def logistic(t):
        return (
            LogisticRegression(alpha=100.0, max_iter=1000, tol=1e-7)
            .fit(x[train], t[train])
            .predict_proba(x)
        )

    q = dict(
        month=prior(y, site, month, train),
        independent=product(logistic(y // 2)[:, 1], logistic(y % 2)[:, 1]),
        multinomial=logistic(y),
    )
    q["trees"] = (
        HistGradientBoostingClassifier(
            max_iter=96,
            max_leaf_nodes=15,
            min_samples_leaf=60,
            learning_rate=0.06,
            l2_regularization=5,
            early_stopping=False,
            random_state=42,
        )
        .fit(x[train], y[train])
        .predict_proba(x)
    )
    target = (y == 3).astype(float)
    reference, base = fit_ridge(ctx, target, train, val, grid=GRID)
    info = dict(magnitude_penalty=base["penalty"])
    for kind in ("gru", "tcn"):
        q[kind], info[kind] = fit_net(kind, seq, x, y, train, val)
    names = ["multinomial", "trees", "gru", "tcn"]
    inputs = np.stack([q[k] for k in names], axis=1)
    q["mean"] = inputs.mean(1)
    q["blend"], w = blend(inputs, y, roles["blend"])
    info["blend"] = dict(zip(names, w))
    for p in q.values():
        if (
            p.shape != (len(y), 4)
            or not np.isfinite(p).all()
            or (p < 0).any()
            or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Invalid joint probabilities")
    p = {k: v[:, 3] for k, v in q.items()}
    p["magnitude"] = reference
    sel = roles["selection"]
    best = min(p, key=lambda k: float(np.mean((p[k][sel] - target[sel]) ** 2)))
    return p, q, info, best, roles


def report(data):
    p, q, info, best, roles = fit(data)
    _, _, y, year, month, site = data
    target = (y == 3).astype(float)
    results = {}
    for split in ("selection", "test"):
        m = roles[split]
        group = year[m] * 12 + month[m]
        metrics = {}
        for name, allp in p.items():
            v = allp[m]
            stats = scores(target[m], v)
            stats.pop("reliability")
            if name in q:
                probs = q[name][m]
                stats["joint_logloss"] = float(
                    -np.log(probs[np.arange(len(v)), y[m]].clip(1e-12, 1)).mean()
                )
                stats["joint_brier"] = float(
                    np.mean(np.sum((probs - np.eye(4)[y[m]]) ** 2, axis=1))
                )
            if split == "test":
                stats["by_site"] = {
                    code: float(
                        np.mean((allp[m & (site == i)] - target[m & (site == i)]) ** 2)
                    )
                    for i, code in enumerate(SITES)
                }
                for ref in ("month", "magnitude", "independent", "trees", "mean"):
                    stats["versus_" + ref] = paired_delta(
                        target[m], v, p[ref][m], group
                    )
            metrics[name] = stats
        results[split] = dict(
            counts=np.bincount(y[m], minlength=4).tolist(), models=metrics
        )
        print(
            split,
            int(m.sum()),
            {k: round(v["brier"], 6) for k, v in metrics.items()},
            flush=True,
        )
    return dict(splits=SPLITS, settings=info, primary=best, results=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--noaa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    records, data = collect(args.noaa)
    result = report(data)
    result["records"] = records
    save(args.out, result)
