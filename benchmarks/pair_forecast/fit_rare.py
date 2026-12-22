"""Fit a small rare-pair network and calibrate it once on disjoint streams."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from coactivity.rare import _features, _logits

SPLITS = {
    "fit": (860601, 131072),
    "selection": (860602, 32768),
    "calibration": (860603, 131072),
}
EPOCHS = 18
WIDTH = 20


def simulate(seed, size, *, lower_incidence=False):
    """One independent stream per row and a single origin at time 64."""
    rng = np.random.default_rng(seed)
    family = rng.choice(4, size, p=[0.45, 0.20, 0.20, 0.15])
    upper = 0.035 if lower_incidence else 0.075
    rate = np.exp(rng.uniform(np.log(0.0005), np.log(upper), size))
    period = rng.choice([7, 10, 12, 14, 20, 24], size)
    phase = rng.integers(0, period)
    persistence = rng.uniform(0.15, 0.8, size)
    split = rng.integers(15, 60, size)
    second = np.exp(rng.uniform(np.log(0.0005), np.log(upper), size))
    prev = rng.random(size) < rate
    history = np.zeros((size, 64), dtype=bool)
    for t in range(65):
        peak = (phase + t) % period == 0
        # Each stream has periodic risk, persistent bursts, a level change,
        # or constant risk. Generate latent outcomes before observation loss.
        q = rate.copy()
        periodic = family == 1
        q[periodic] = np.where(
            peak, np.minimum(0.85, rate * period * 0.85), rate * 0.15
        )[periodic]
        burst = family == 2
        q[burst] = np.where(prev, persistence, rate * (1 - persistence) / (1 - rate))[
            burst
        ]
        change = (family == 3) & (t >= split)
        q[change] = second[change]
        prev = rng.random(size) < q
        if t < 64:
            history[:, t] = prev
    dropout = rng.uniform(0, 0.35, (size, 1))
    missing = rng.random(history.shape) < dropout
    missing |= (
        history & (rng.random((size, 1)) < 0.15) & (rng.random(history.shape) < 0.50)
    )
    width = rng.choice([0, 0, 0, 5, 10, 18], size)
    start = rng.integers(0, 65 - width)
    index = np.arange(64)
    missing |= (start[:, None] <= index) & (index < (start + width)[:, None])
    keep = (missing.sum(1) <= 32) & (~missing[:, -8:]).any(1)
    x = np.where(missing, np.nan, history.astype(float))
    return x[keep], q[keep], prev[keep].astype(float)


def calibrate(z, y):
    """Regularized logit recalibration, with identity for a single-class split."""
    if len(y) == 0 or np.unique(y).size < 2:
        return 0.0, 1.0
    center = z.mean()
    design = np.column_stack([np.ones(len(z)), z - center])

    def objective(w):
        linear = z + design @ w
        residual = expit(linear) - y
        return np.sum(np.logaddexp(0, linear) - y * linear) + 0.5 * (
            w @ w
        ), design.T @ residual + w

    model = minimize(
        objective,
        np.zeros(2),
        jac=True,
        bounds=[(None, None), (-1, None)],
        method="L-BFGS-B",
    )
    if not model.success:
        raise RuntimeError(model.message)
    a, b = model.x
    return float(a - b * center), float(1 + b)


def fit(train, selection):
    x, q, _ = train
    vx, vq, _ = selection
    a = _features(x)
    mean = a.mean(0)
    scale = np.maximum(a.std(0), 0.05)

    def standardized(z):
        return torch.from_numpy(((z - mean) / scale).clip(-8, 8))

    inputs = standardized(a)
    valid = standardized(_features(vx))
    target = torch.from_numpy(q)
    torch.manual_seed(860600)
    net = nn.Sequential(
        nn.Linear(a.shape[1], WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1)
    ).double()
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.002)
    losses = []
    for epoch in range(1, EPOCHS + 1):
        for idx in torch.randperm(len(a)).split(1024):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(inputs[idx])[:, 0], target[idx]
            )
            loss.backward()
            opt.step()
        with torch.no_grad():
            scores = net(valid)[:, 0].sigmoid().numpy()
            risk = float(np.mean((scores - vq) ** 2))
            if not losses or risk < min(losses):
                best = dict(
                    mean=mean.tolist(),
                    scale=scale.tolist(),
                    hidden=net[0].weight.T.tolist(),
                    bias=net[0].bias.tolist(),
                    weight=net[2].weight[0].tolist(),
                    intercept=net[2].bias.item(),
                )
                choice = epoch
                held = scores.copy()
            losses.append(risk)
    replay = expit(_logits(best, _features(vx)))
    np.testing.assert_allclose(replay, held, rtol=0, atol=1e-12)
    return best, dict(
        epoch=choice,
        selection_excess=losses,
        parameters=sum(p.numel() for p in net.parameters()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train = simulate(*SPLITS["fit"])
    selection = simulate(*SPLITS["selection"])
    model, info = fit(train, selection)
    cal = simulate(*SPLITS["calibration"], lower_incidence=True)
    x, _, y = cal
    z = _logits(model, _features(x))
    model["offset"], model["slope"] = calibrate(z, y)
    raw = (json.dumps(model, sort_keys=True, allow_nan=False, indent=2) + "\n").encode(
        "ascii"
    )
    np.testing.assert_allclose(
        _logits(json.loads(raw), _features(x)), z, rtol=0, atol=1e-12
    )
    args.asset.write_bytes(raw)
    info.update(
        asset_sha256=hashlib.sha256(raw).hexdigest(),
        slope=model["slope"],
        offset=model["offset"],
        splits={
            k: dict(
                seed=SPLITS[k][0],
                total=SPLITS[k][1],
                eligible=len(v[0]),
                positive=int(v[2].sum()),
            )
            for k, v in zip(SPLITS, (train, selection, cal))
        },
        versions=dict(numpy=np.__version__, torch=str(torch.__version__)),
    )
    print(
        info["splits"],
        info["epoch"],
        info["offset"],
        info["slope"],
        info["asset_sha256"],
    )
    args.report.write_text(
        json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
