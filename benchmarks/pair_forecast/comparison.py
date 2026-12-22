"""Frozen four-stratum experiment. Optimize on validation, report each test stratum.

Synthetic training outcomes are simulator truth, even inside a later measurement
gap. This is supervised domain randomization and assumes no labels at deployment.
"""

import argparse
from pathlib import Path
import hashlib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
import torch

import simulation
from train import scores, save, paired_delta, baselines
from coactivity.forecast import _features, _probabilities, read_model
from coactivity.online import online_predictions

CASES = ("stationary", "shift", "outage", "cycles")
# Same number of training streams for each estimator. No test/validation overlap.
SEEDS = {"train": 32440, "validation": 41880, "test": 73150}
ARMS = ("standard", "varied", "stacked")
STEPS = (32, 96)
OPTIONS = dict(
    max_leaf_nodes=15,
    learning_rate=0.06,
    min_samples_leaf=60,
    l2_regularization=5.0,
    random_state=42,
    early_stopping=False,
)


def split(name, case):
    seed = SEEDS[name] + CASES.index(case)
    count, begin, length = {
        "train": (300, 72, 12),
        "validation": (180, 108, 16),
        "test": (480, 144, 16),
    }[name]
    return seed, count, begin, length


def sample(name, case):
    cfg = split(name, case)
    return simulation.generate(
        *cfg,
        shift=case == "shift",
        periods=(7, 11, 13, 19) if case == "cycles" else None,
        selective_outage=case in ("shift", "outage"),
    )


def design(x, experts=None):
    experts = online_predictions(x) if experts is None else experts
    return np.column_stack([_features(x), experts["mixture"], experts["changepoint"]])


def select(losses):
    if not losses or any(set(v) != set(CASES) for v in losses.values()):
        raise ValueError("Expected only four validation cases")
    return min(losses, key=lambda m: np.mean([losses[m][k] for k in CASES]))


def train_trees():
    dev = [sample("train", k)[:2] for k in CASES]
    x, y = (np.concatenate(v) for v in zip(*dev))
    sx, sy = simulation.generate(32430, 1200, 72, 12)[:2]
    valid = {k: sample("validation", k)[:2] for k in CASES}
    vx = {k: design(v[0]) for k, v in valid.items()}
    models = {}
    losses = {}
    for m, (a, b) in zip(
        ARMS, [(_features(sx), sy), (_features(x), y), (design(x), y)]
    ):
        candidates = {}
        for steps in STEPS:
            model = HistGradientBoostingClassifier(max_iter=steps, **OPTIONS).fit(a, b)
            key = m + "-" + str(steps)
            candidates[key] = model
            losses[key] = {
                k: float(
                    np.mean(
                        (model.predict_proba(t[:, : a.shape[1]])[:, 1] - valid[k][1])
                        ** 2
                    )
                )
                for k, t in vx.items()
            }
        best = select({k: losses[k] for k in candidates})
        models[m] = (best, candidates[best])
    return models, losses, dict(standard=len(sy), varied=len(y), stacked=len(y))


def test(models, weights, bolt):
    predictors = {}
    if weights:
        for name in ("linear", "scratch"):
            p = read_model(weights / (name + ".json"))
            predictors[name] = lambda a, p=p: _probabilities(p, a)
        if bolt:
            from bolt import load_adapter

            for key in ("probe", "tuned"):
                predictors[key] = load_adapter(bolt, weights, key)
    report = {}
    for case in CASES:
        x, y, groups, family, total = sample("test", case)
        experts = online_predictions(x)
        z = design(x, experts)
        pred = {
            "recent4": baselines(x, 0.5)["recent4"],
            **experts,
            **{k: fn(x) for k, fn in predictors.items()},
        }
        for name, (_, model) in models.items():
            pred[name] = model.predict_proba(z[:, : model.n_features_in_])[:, 1]
        result = dict(total=total, scored=len(y), positive=int(y.sum()), models={})
        for m, p in pred.items():
            metrics = scores(y, p)
            result["models"][m] = {k: metrics[k] for k in ("brier", "logloss", "ece")}
        result["contrasts"] = {}
        for name, base in [
            ("mixture", "recent4"),
            ("changepoint", "recent4"),
            ("varied", "standard"),
            ("stacked", "varied"),
            ("stacked", "mixture"),
            ("stacked", "changepoint"),
            ("stacked", "linear"),
            ("stacked", "tuned"),
        ]:
            if base in pred:
                result["contrasts"][name + "-" + base] = paired_delta(
                    y, pred[name], pred[base], groups
                )
        result["by_regime"] = {
            k: {
                m: float(((p[family == k] - y[family == k]) ** 2).mean())
                for m, p in pred.items()
            }
            for k in simulation.REGIMES
        }
        report[case] = result
        print(
            case,
            len(y),
            {m: round(s["brier"], 5) for m, s in result["models"].items()},
            flush=True,
        )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--bolt", type=Path)
    args = parser.parse_args()
    if args.bolt and not args.weights:
        parser.error("--bolt needs trained --weights")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    trained, losses, counts = train_trees()
    report = dict(
        versions={"numpy": np.__version__, "sklearn": sklearn.__version__},
        seeds=SEEDS,
        options=OPTIONS,
        training_rows=counts,
        validation=losses,
        selected={k: v[0] for k, v in trained.items()},
        primary=select(losses),
    )
    if args.weights:
        report["models"] = {
            n: hashlib.sha256((args.weights / (n + ".json")).read_bytes()).hexdigest()
            for n in ("linear", "scratch")
        }
    print("validation choices", report["selected"], report["primary"], flush=True)
    report["test"] = test(trained, args.weights, args.bolt)
    save(args.out, report)


if __name__ == "__main__":
    main()
