"""One held-out origin per stream. Exact probabilities, common clocks and rare pairs."""

import argparse
from pathlib import Path

import numpy as np

from train import paired_delta, save, scores
from coactivity.boost import _predict
from coactivity.online import online_predictions


def case(name, seed, n=1024):
    r = np.random.default_rng(seed)
    phase = r.uniform(-np.pi, np.pi, (n, 1))
    margin = 0.5 + 0.32 * np.cos(2 * np.pi * np.arange(65) / 9 + phase)
    if name == "rare":
        margin[:] = 0.08
    lower = np.maximum(0, 2 * margin - 1)
    independent = margin**2
    probabilities = {
        "rare": independent,
        "clock": independent,
        "positive": 0.8 * margin + 0.2 * independent,
        "negative": 0.8 * lower + 0.2 * independent,
        "block_gap": independent,
    }
    # Four state probabilities in order 00, 01, 10, 11. Marginals are equal.
    both = probabilities[name]
    joint = np.stack(
        [1 - 2 * margin + both, margin - both, margin - both, both], axis=2
    )
    if joint.min() < 0 or not np.allclose(joint.sum(2), 1):
        raise ValueError("Invalid simulator probabilities")
    observed = (r.random(margin.shape) < both).astype(float)
    x = observed[:, :64].copy()
    if name == "block_gap":
        start = r.integers(0, 51, (n, 1))
        x[(start <= np.arange(64)) & (np.arange(64) < start + 14)] = np.nan
    ok = np.isfinite(x[:, -8:]).any(1)
    x = x[ok]
    y = observed[ok, -1]
    oracle = both[ok, -1]
    p = dict(
        oracle=oracle,
        history=(np.nansum(x, 1) + 0.5) / (np.isfinite(x).sum(1) + 1),
        **online_predictions(x),
        boosted=_predict(x),
    )
    out = {}
    for key, values in p.items():
        stats = scores(y, values)
        stats.pop("reliability")
        stats.update(
            mean=float(values.mean()),
            excess_risk=float(np.mean((values - oracle) ** 2)),
        )
        out[key] = stats
    return dict(
        seed=seed,
        eligible=len(y),
        total=n,
        positive=int(y.sum()),
        models=out,
        boosted_minus_mixture=paired_delta(
            y, p["boosted"], p["mixture"], np.arange(len(y))
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    names = ("rare", "clock", "positive", "negative", "block_gap")
    report = {k: case(k, 86525 + i) for i, k in enumerate(names)}
    save(args.out, report)
    for k, v in report.items():
        print(
            k,
            v["eligible"],
            v["positive"],
            {a: round(s["excess_risk"], 5) for a, s in v["models"].items()},
        )
