"""Repeated-observation estimator for small aligned sensor graphs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, islice
import math

import networkx as nx
import numpy as np

from ._blocks import _partition, _support, _consolidate, _seed_pairs


@dataclass(frozen=True)
class Decision:
    labels: dict | None
    reason: str


def _observations(graphs):
    layers = tuple(islice(graphs, 11))
    if not 4 <= len(layers) <= 10:
        raise ValueError("Supply four to ten independent observations")
    support = [_support(g)[0] for g in layers]
    if len({id(g) for g in layers}) != len(layers):
        raise ValueError("Supply distinct observation graphs")
    nodes = list(support[0])
    if any(set(g) != set(nodes) for g in support):
        raise ValueError("Each sensor must be observed in every layer")
    return nodes, np.stack(
        [nx.to_numpy_array(g, nodelist=nodes, weight=None) for g in support]
    )


def _unstable(samples):
    # Conditional on a dyad occurring c times, assign those c hits uniformly
    # to t observations. Scan all balanced splits for excess concentration.
    t = len(samples)
    k = t // 2
    mu = np.zeros(t + 1)
    var = np.zeros(t + 1)
    for c in range(t + 1):
        for a in range(max(0, c - t + k), min(k, c) + 1):
            mass = math.comb(k, a) * math.comb(t - k, c - a) / math.comb(t, c)
            val = (a - k * c / t) ** 2
            mu[c] += mass * val
            var[c] += mass * val**2
    total = samples.sum(axis=0).astype(int)
    limit = mu[total].sum() + 3.25 * math.sqrt(max(0, (var - mu**2)[total].sum()))
    splits = np.array(list(combinations(range(t), k)))
    if 2 * k == t:
        splits = splits[splits[:, 0] == 0]
    weights = np.zeros((len(splits), t))
    weights[np.arange(len(splits))[:, None], splits] = 1
    scores = ((weights - k / t) @ samples) ** 2
    return scores.sum(axis=1).max() > limit + 1e-8


def _rates(x, t):
    """Two binomial components fit to the empirical frequency histogram."""
    h = np.bincount(x.astype(int), minlength=t + 1)
    hits = np.arange(t + 1)
    mean = x.mean() / t
    p, q, alpha = min(0.99, mean + 1 / t), mean / 2, 0.35
    for _ in range(70):
        odds = (
            math.log(alpha / (1 - alpha))
            + hits * math.log(p / q)
            + (t - hits) * math.log((1 - p) / (1 - q))
        )
        hi = h / (1 + np.exp(-np.clip(odds, -60, 60)))
        lo = h - hi
        p = (hi @ hits + 0.5) / (t * hi.sum() + 1)
        q = (lo @ hits + 0.5) / (t * lo.sum() + 1)
        alpha = (hi.sum() + 0.5) / (h.sum() + 1)
    return p, q


def partition(graphs):
    """Fit a stable partition or abstain. All layers must have equal exposure.

    Use only on small aligned simple graphs with positive finite edge
    strengths. Absent edges mean observed zeros. Repeated measurements of
    the same fixed graph are not independent evidence. Numeric tie breaks
    may depend on the first layer's insertion order.
    """
    nodes, obs = _observations(graphs)
    t, counts = len(obs), obs.sum(axis=0)
    n = len(nodes)
    i, j = np.triu_indices(n, 1)
    x = counts[i, j]
    if n < 4 or x.max() == 0 or x.min() == t:
        return Decision(None, "uninformative")
    if _unstable(obs[:, i, j]):
        return Decision(None, "unstable")
    p, q = _rates(x, t)
    if p <= q:
        return Decision(None, "no_contrast")
    labels = np.arange(n)
    for step in range(4):
        w = counts * math.log(p / q) + (t - counts) * math.log((1 - p) / (1 - q))
        np.fill_diagonal(w, 0)
        before = labels.copy()
        if step:
            _seed_pairs(w, labels)
        _consolidate(w, labels, 0.8)
        same = labels[i] == labels[j]
        if same.all() or not same.any():
            return Decision(None, "trivial")
        p = (x[same].sum() + 0.5) / (same.sum() * t + 1)
        q = (x[~same].sum() + 0.5) / ((~same).sum() * t + 1)
        if p <= q:
            return Decision(None, "no_contrast")
        if np.array_equal(labels, before):
            break
    rate = np.where(same, p, q)
    mu = x.mean() / t
    gain = x @ np.log(rate / mu) + (t - x) @ np.log((1 - rate) / (1 - mu))
    size = np.bincount(labels)[labels]
    if gain + np.log(size / n).sum() < n / 2:
        return Decision(None, "insufficient_gain")
    variance = t * rate * (1 - rate)
    if ((x - t * rate) ** 2).sum() > 1.35 * variance.sum():
        return Decision(None, "pair_dispersion")
    expected = t * ((size - 1) * p + (n - size) * q)
    residual = ((counts.sum(axis=1) - expected) ** 2).sum() / (2 * variance.sum())
    if not 0.35 < residual < 2.0:
        return Decision(None, "degree_dispersion")
    support = nx.from_numpy_array(counts)
    out = _partition(support, dict(enumerate(labels)))
    if out is None:
        return Decision(None, "unsupported")
    return Decision({v: out[k] for k, v in enumerate(nodes)}, "offer")
