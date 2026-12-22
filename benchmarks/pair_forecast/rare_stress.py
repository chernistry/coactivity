"""Frozen one-step stress cases for the synthetic rare-event specialist.

One origin per independent stream. Only the simulator knows the latent rate
or clock phase. Excess risk uses the generating probability, so it includes
the cost of that missing information even for an optimal history-only rule.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

STREAMS = 4096
HISTORY = 64
MIN_OBSERVED = 32
RECENT = 8
CASES = {
    "rare": (930101, dict(p=0.0064)),
    "heterogeneous": (930102, dict(log_uniform_min=0.0005, log_uniform_max=0.04)),
    "seasonal": (930103, dict(period=12, peak=0.06, off_peak=0.001)),
    "markov": (930104, dict(after_zero=0.002, after_one=0.7)),
    "selective_gaps": (
        930105,
        dict(p=0.012, hide_one=0.8, hide_zero=0.1, block_min=4, block_max=40),
    ),
    "common": (930106, dict(p=0.25)),
}


def simulate(name, rng, n):
    """Generate complete paths, then hide history only. Return (x, y, oracle)."""
    _, params = CASES[name]
    shape = (n, HISTORY + 1)
    if name == "markov":
        enter, stay = params["after_zero"], params["after_one"]
        u = rng.random(shape)
        states = np.empty(shape, dtype=bool)
        states[:, 0] = u[:, 0] < enter / (enter + 1 - stay)
        for t in range(1, HISTORY + 1):
            q = np.where(states[:, t - 1], stay, enter)
            states[:, t] = u[:, t] < q
    else:
        if name == "heterogeneous":
            low, high = params["log_uniform_min"], params["log_uniform_max"]
            rates = np.exp(rng.uniform(np.log(low), np.log(high), (n, 1)))
        elif name == "seasonal":
            period = params["period"]
            phase = rng.integers(0, period, (n, 1))
            peak = (np.arange(HISTORY + 1) + phase) % period == 0
            rates = np.where(peak, params["peak"], params["off_peak"])
        else:
            rates = np.full((n, 1), params["p"])
        states = rng.random(shape) < rates
        q = rates[:, -1]

    x = states[:, :HISTORY].astype(float)
    if name == "selective_gaps":
        mask = rng.random(x.shape) < np.where(
            x == 1, params["hide_one"], params["hide_zero"]
        )
        length = rng.integers(params["block_min"], params["block_max"] + 1, (n, 1))
        start = rng.integers(0, HISTORY - length + 1)
        t = np.arange(HISTORY)
        x[mask | ((start <= t) & (t < start + length))] = np.nan
    return x, states[:, -1].astype(float), q


def eligible(x):
    known = np.isfinite(x)
    return (known.sum(1) >= MIN_OBSERVED) & known[:, -RECENT:].any(1)


def forecasts(x):
    from coactivity.boost import _predict as boosted
    from coactivity.online import online_predictions
    from coactivity.rare import _predict as rare

    return dict(
        history=(np.nansum(x, 1) + 0.5) / (np.isfinite(x).sum(1) + 1),
        mixture=online_predictions(x)["mixture"],
        boosted=boosted(x),
        rare_raw=rare(x, calibrated=False),
        rare=rare(x),
    )


def case(name, risks=None):
    from rare_metrics import metrics, paired

    seed, params = CASES[name]
    x, y, q = simulate(name, np.random.default_rng(seed), STREAMS)
    keep = eligible(x)
    y, q = y[keep], q[keep]
    predictions = dict(oracle=q, **forecasts(x[keep]))
    models = {}
    for model, p in predictions.items():
        if p.shape != y.shape or not ((0 <= p) & (p <= 1)).all():
            raise ValueError(f"Invalid probabilities for {model}")
        models[model] = dict(metrics(y, p), excess_risk=float(np.mean((p - q) ** 2)))

    if risks is not None and name != "common":
        risks.append({key: (p - q) ** 2 for key, p in predictions.items()})

    # For binary outcomes, the conditional expected Brier difference equals
    # the difference in squared errors to q. Pair both on the same origins.
    groups = np.arange(len(y))
    brier, excess = {}, {}
    for ref in ("history", "rare_raw", "boosted", "mixture"):
        key = f"rare_minus_{ref}"
        brier[key] = paired(y, predictions["rare"], predictions[ref], groups)
        excess[key] = paired(q, predictions["rare"], predictions[ref], groups)
    return dict(
        seed=seed,
        settings=dict(
            rng="numpy.default_rng",
            history_windows=HISTORY,
            horizon=1,
            origins_per_stream=1,
            min_observed=MIN_OBSERVED,
            recent_windows=RECENT,
            min_recent_observed=1,
            **params,
        ),
        total=STREAMS,
        eligible=len(y),
        positive=int(y.sum()),
        oracle_mean=float(q.mean()),
        models=models,
        paired_brier=brier,
        paired_excess_risk=excess,
    )


def macro(risks):
    """Weight each rare scenario equally, resampling streams within scenario."""
    if len(risks) != 5:
        raise ValueError("Expected five rare scenarios")
    scores = {k: float(np.mean([r[k].mean() for r in risks])) for k in risks[0]}
    rng = np.random.default_rng(3217)
    refs = ("history", "mixture", "boosted", "rare_raw")
    draws = np.zeros((2000, len(refs)))
    for row in risks:
        delta = np.column_stack([row["rare"] - row[k] for k in refs])
        n = len(delta)
        for start in range(0, len(draws), 100):
            idx = rng.integers(0, n, (100, n))
            draws[start : start + 100] += delta[idx].mean(1) / len(risks)
    return dict(
        excess_risk=scores,
        rare_minus={
            ref: dict(
                delta=scores["rare"] - scores[ref],
                interval95=np.quantile(draws[:, i], [0.025, 0.975]).tolist(),
            )
            for i, ref in enumerate(refs)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    risks = []
    report = {name: case(name, risks) for name in CASES}
    report["rare_mean"] = macro(risks)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
