"""Paired bootstrap for mean loss differences: region x time block."""

import numpy as np

DRAWS = 200_000
SEED = 20261223


def table(region, block, diff):
    """Sum and count of the paired difference per (region, block) cell, and the block of every column."""
    r = np.unique(region, return_inverse=True)[1]
    blocks, b = np.unique(block, return_inverse=True)
    shape = (r.max() + 1, len(blocks))
    flat = r * shape[1] + b
    v = np.bincount(flat, weights=diff, minlength=shape[0] * shape[1]).reshape(shape)
    n = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape).astype(float)
    return v, n, blocks


def cells(region, block, diff):
    return table(region, block, diff)[:2]


def draws(v, n, kind="crossed", n_draws=DRAWS, seed=SEED, chunk=2000):
    """crossed: regions and blocks resampled independently.
    cells: each (region, block) cell is a unit. regions / blocks: one-way.
    """
    rng = np.random.default_rng(seed)
    out, left = [], n_draws
    if kind == "cells":
        keep = n.ravel() > 0
        v, n = v.ravel()[keep][:, None], n.ravel()[keep][:, None]
        kind = "regions"
    if kind == "regions":
        v, n = v.sum(1), n.sum(1)
    elif kind == "blocks":
        v, n = v.sum(0), n.sum(0)
    while left:
        m = min(left, chunk)
        if kind == "crossed":
            wr = rng.multinomial(v.shape[0], np.full(v.shape[0], 1 / v.shape[0]), m).astype(float)
            wb = rng.multinomial(v.shape[1], np.full(v.shape[1], 1 / v.shape[1]), m).astype(float)
            num = ((wr @ v) * wb).sum(1)
            den = ((wr @ n) * wb).sum(1)
        else:
            w = rng.multinomial(len(v), np.full(len(v), 1 / len(v)), m).astype(float)
            num, den = w @ v, w @ n
        out.append(num[den > 0] / den[den > 0])
        left -= m
    return np.concatenate(out)


def summary(v, n, level=0.99, kind="crossed", n_draws=DRAWS, seed=SEED):
    x = draws(v, n, kind, n_draws, seed)
    lo, hi = np.quantile(x, [(1 - level) / 2, (1 + level) / 2])
    return dict(
        mean=float(v.sum() / n.sum()), low=float(lo), high=float(hi),
        share_ge_0=float((x >= 0).mean()), sd=float(x.std()), level=level, unit=kind,
    )


def stratified(parts, level=0.99, n_draws=DRAWS, seed=SEED, chunk=2000):
    """Deciding interval. parts: one `table` per stratum (river_study.STRATUM).

    Regions are resampled within each stratum. Time blocks are resampled once and
    carry the same weight in every stratum, because countries can share weather.
    """
    rng = np.random.default_rng(seed)
    union = np.unique(np.concatenate([blocks for _, _, blocks in parts]))
    columns = [np.searchsorted(union, blocks) for _, _, blocks in parts]
    out, left = [], n_draws
    while left:
        m = min(left, chunk)
        wb = rng.multinomial(len(union), np.full(len(union), 1 / len(union)), m).astype(float)
        num = den = 0
        for (v, n, _), k in zip(parts, columns):
            wr = rng.multinomial(len(v), np.full(len(v), 1 / len(v)), m).astype(float)
            num = num + ((wr @ v) * wb[:, k]).sum(1)
            den = den + ((wr @ n) * wb[:, k]).sum(1)
        out.append(num[den > 0] / den[den > 0])
        left -= m
    x = np.concatenate(out)
    lo, hi = np.quantile(x, [(1 - level) / 2, (1 + level) / 2])
    mean = sum(v.sum() for v, _, _ in parts) / sum(n.sum() for _, n, _ in parts)
    return dict(mean=float(mean), low=float(lo), high=float(hi), share_ge_0=float((x >= 0).mean()),
                sd=float(x.std()), level=level, unit="regions within stratum x shared time blocks")
