"""Generate synthetic non-personal graphs and compare blind partitions."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np

from .methods import METHODS, Comparison, adjusted_rand

# (within and between probabilities, external weight multiplier, log weight SD)
FAMILIES = {
    "balanced": (0.36, 0.045, 1.0, 0.25),
    "uneven_sparse": (0.24, 0.025, 0.9, 0.35),
    "small_blocks": (0.58, 0.019, 0.8, 0.3),
    "hubs": (0.32, 0.035, 1.0, 0.25),
    "disconnected": (0.30, 0.065, 0.9, 0.4),
    "weak_bridges": (0.23, 0.12, 0.3, 0.35),
    "weight_noise": (0.38, 0.04, 1.0, 0.95),
    "weak_signal": (0.19, 0.085, 1.0, 0.5),
}
NULLS = {"random": (0.08, 0.08, 1.0, 0.5), "random_hubs": (0.08, 0.08, 1.0, 0.5)}
DEVELOPMENT = 94108
HOLDOUT = 539073
DEV_REPS = 16
TEST_REPS = 100
BOOTSTRAP_SEED = 225168
DRAWS = 10000
SELECTED = "consensus_refit"
ROOT = Path(__file__).resolve().parents[2]


def sample(family, split, trial):
    """Shuffle memberships before simulating edges. No labels in graph metadata."""
    params = {**FAMILIES, **NULLS}
    inside, outside, attenuation, noise = params[family]
    rng = np.random.default_rng([split, list(params).index(family), trial])
    n = int(rng.integers(96, 145))
    k = int(rng.integers(12, 17) if family == "small_blocks" else rng.integers(4, 8))
    membership = np.arange(n) % k
    if family == "uneven_sparse":
        membership[6 * k :] = rng.choice(k, n - 6 * k, p=rng.dirichlet(np.ones(k)))
    if family == "disconnected":
        membership[-8:] = k + np.arange(8)
    rng.shuffle(membership)
    i, j = np.triu_indices(n, 1)
    same = membership[i] == membership[j]
    p = np.where(same, inside, outside)
    if family == "disconnected":
        p *= (
            (membership[i] % 2 == membership[j] % 2)
            & (membership[i] < k)
            & (membership[j] < k)
        )
    if family in ("hubs", "random_hubs"):
        propensity = rng.lognormal(-0.18, 0.6, n)
        p *= propensity[i] * propensity[j]
    keep = rng.random(len(p)) < np.minimum(p, 1)
    w = rng.lognormal(0, noise, keep.sum()) * np.where(same[keep], 1, attenuation)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_weighted_edges_from(zip(i[keep].tolist(), j[keep].tolist(), w.tolist()))
    return g, dict(enumerate(membership.tolist()))


def code_hashes():
    paths = (
        "benchmarks/community_selection/methods.py",
        "benchmarks/community_selection/study.py",
        "coactivity/communities.py",
    )
    return {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths
    }


def development():
    scores = {}
    for family in FAMILIES:
        rows = []
        for trial in range(DEV_REPS):
            graph, truth = sample(family, DEVELOPMENT, trial)
            run = Comparison(graph)
            rows.append(
                [
                    adjusted_rand(truth, run.evaluate(name))
                    for name in ("baseline", *METHODS)
                ]
            )
        scores[family] = np.mean(rows, axis=0)
    macro = np.mean(list(scores.values()), axis=0)
    return {
        "seed": DEVELOPMENT,
        "source_sha256": code_hashes(),
        "per_family": DEV_REPS,
        "columns": ["mean", *FAMILIES],
        "ari": {
            name: [round(float(row[i]), 8) for row in (macro, *scores.values())]
            for i, name in enumerate(("baseline", *METHODS))
        },
        "winner": METHODS[np.argmax(macro[1:])],
    }


def paired_interval(deltas):
    """Resample paired graphs within each fixed family, weighting families equally."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.zeros(DRAWS)
    for values in deltas:
        draws += rng.choice(values, size=(DRAWS, len(values))).mean(axis=1)
    return np.quantile(draws / len(deltas), [0.005, 0.995]).tolist()


def same_source(recorded):
    """Accept the recorded source, or a later one whose replay was checked."""
    current = code_hashes()
    revisions = json.loads(
        (ROOT / "research/source-revisions.json").read_text(encoding="utf-8")
    )
    return recorded.keys() == current.keys() and all(
        digest == current[path] or [digest, current[path]] in revisions.get(path, [])
        for path, digest in recorded.items()
    )


def check_selection(receipt):
    if not same_source(receipt["source_sha256"]):
        raise ValueError("Frozen community comparison source differs")
    scores = receipt["ari"]
    if set(scores) != {"baseline", *METHODS} or receipt["columns"] != [
        "mean",
        *FAMILIES,
    ]:
        raise ValueError("Incomplete comparison")
    if receipt["seed"] != DEVELOPMENT or receipt["per_family"] != DEV_REPS:
        raise ValueError("Development sample differs")
    for row in scores.values():
        if len(row) != len(FAMILIES) + 1 or not np.isclose(
            row[0], np.mean(row[1:]), rtol=0, atol=1e-8
        ):
            raise ValueError("Inconsistent development mean")
    if receipt["winner"] != SELECTED or SELECTED != max(
        METHODS, key=lambda m: scores[m][0]
    ):
        raise ValueError("Frozen selection differs")


def holdout():
    receipt = ROOT / "research/community-selection-results/development.json"
    check_selection(json.loads(receipt.read_text(encoding="utf-8")))
    methods = ("baseline", SELECTED)
    times = dict.fromkeys(methods, 0.0)
    pairs = {}
    families = {}
    nulls = {}
    for family in (*FAMILIES, *NULLS):
        rows = []
        for trial in range(TEST_REPS):
            graph, truth = sample(family, HOLDOUT, trial)
            row = []
            for method in methods:
                start = time.perf_counter()
                partition = Comparison(graph).evaluate(method)
                times[method] += time.perf_counter() - start
                sizes = Counter(partition.values())
                row.append(
                    (
                        adjusted_rand(truth, partition),
                        len(sizes),
                        max(sizes.values()) / len(graph),
                    )
                )
            rows.append(row)
        values = np.array(rows)
        ari = values[:, :, 0]
        if family in NULLS:
            nulls[family] = {
                name: {
                    "sham_ari_mean": ari[:, i].mean(),
                    "sham_ari_max": ari[:, i].max(),
                    "sham_ari_above_0.10": int((ari[:, i] > 0.10).sum()),
                    "mean_groups": values[:, i, 1].mean(),
                    "multi_group_graphs": int((values[:, i, 1] > 1).sum()),
                    "mean_largest_group_share": values[:, i, 2].mean(),
                }
                for i, name in enumerate(methods)
            }
            continue
        pairs[family] = ari
        delta = ari[:, 1] - ari[:, 0]
        families[family] = {
            "baseline": ari[:, 0].mean(),
            SELECTED: ari[:, 1].mean(),
            "change": delta.mean(),
            "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()),
            "worst_trial": int(delta.argmin()),
            "worst_change": delta.min(),
        }
    macro = np.mean([v.mean(axis=0) for v in pairs.values()], axis=0)
    interval = paired_interval([v[:, 1] - v[:, 0] for v in pairs.values()])
    print("Total partition seconds, including nulls", times)
    return {
        "seed": HOLDOUT,
        "per_family": TEST_REPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "draws": DRAWS,
        "development_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
        "baseline": macro[0],
        SELECTED: macro[1],
        "change": macro[1] - macro[0],
        "paired_99": interval,
        "pass": interval[0] > 0,
        "planted": families,
        "nulls": nulls,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "holdout"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path to preserve existing results")
    start = time.perf_counter()
    result = development() if args.stage == "development" else holdout()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{args.stage}: {time.perf_counter() - start:.2f}s")
