"""Remove positives or the same number of random observations in matched pairs."""

import argparse
from pathlib import Path
import torch
import numpy as np
from train import generate, baselines, paired_delta, scores, save, _probabilities
from coactivity.forecast import read_model, LENGTH, SUPPORT
from bolt import load_adapter


def matched(seed=504):
    x, y, stream, _, total = generate(seed, 1200, 112, 1)
    biased = x.copy()
    random = x.copy()
    rng = np.random.default_rng(seed + 1)
    for i, row in enumerate(x):
        hits = np.flatnonzero((row == 1) & (rng.random(LENGTH) < 0.35))
        others = rng.choice(np.flatnonzero(np.isfinite(row)), len(hits), replace=False)
        biased[i, hits] = np.nan
        random[i, others] = np.nan
    trials = dict(original=x, random=random, positive=biased)
    assert np.array_equal(np.isnan(random).sum(1), np.isnan(biased).sum(1))
    support = {
        k: (np.isfinite(a).sum(1) >= SUPPORT) & np.isfinite(a[:, -8:]).any(1)
        for k, a in trials.items()
    }
    ok = np.logical_and.reduce(list(support.values()))
    return (
        {k: v[ok] for k, v in trials.items()},
        y[ok],
        stream[ok],
        dict(
            total=total,
            common=int(ok.sum()),
            eligible={k: int(v.sum()) for k, v in support.items()},
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--bolt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    x, y, group, stats = matched()
    pred = {k: dict(recent4=baselines(v, 0.5)["recent4"]) for k, v in x.items()}
    for name in ("linear", "scratch", "probe", "tuned"):
        if name in ("linear", "scratch"):
            model = read_model(args.weights / (name + ".json"))

            def estimate(a):
                return _probabilities(model, a)
        else:
            estimate = load_adapter(args.bolt, args.weights, name)
        for k, v in x.items():
            pred[k][name] = estimate(v)
    out = {"support": stats, "results": {}, "delta": {}}
    for k, row in pred.items():
        res = {n: scores(y, p) for n, p in row.items()}
        out["results"][k] = res
        print(k, len(y), {m: round(r["brier"], 5) for m, r in res.items()})
    for name, p in pred["positive"].items():
        out["delta"][name] = paired_delta(y, p, pred["random"][name], group)
    save(args.out, out)


if __name__ == "__main__":
    main()
