"""Scores, block bootstrap over calendar years and the decision rules of the study.

``fast`` and ``slow`` are the two onset corrections under test. Step 1 asks whether ``fast`` improves on
``conserved`` and ``release``. Step 2 asks whether ``slow`` should replace it and counts only if step 1 passes.
"""

import numpy as np

METHODS = ["release", "pooled", "conserved", "fast", "slow"]
# (persistent scale, recent scale, memory in days) of the onset correction.
CONSTANTS = dict(fast=(80.0, 10.0, 30.0), slow=(160.0, 20.0, 60.0))
RELEASE, CONSERVED, FAST, SLOW = (METHODS.index(k) for k in ("release", "conserved", "fast", "slow"))
CANDIDATES = (("fast", FAST), ("slow", SLOW))
COMPARATORS = (("conserved", CONSERVED), ("release", RELEASE))

REPS = 100_000
BATCH = 10_000
SEEDS = (2026122301, 2026122302, 2026122303, 2026122304, 2026122305)
BLOCK = 2
MIN_YEARS = 30
MIN_EVENTS = 100  # A panel with fewer starts is reported as sparse.
ENDPOINTS = ("onset", "all")
SCORES = (("loss", "log_loss"), ("square", "brier"))


def aggregate(r, year, sites):
    """Sums of one panel and year over all scored days and over days on which an event could start."""
    p = [r[name] for name in ("baseline", *METHODS[1:])]
    if not all(np.array_equal(np.isfinite(x), np.isfinite(p[0])) for x in p):
        raise ValueError("methods must forecast the same days")
    scored = np.isfinite(r["baseline"]) & r["paired"]
    groups = {}
    for name, mask in (("onset", scored & (r["state"] == 0)), ("all", scored)):
        y = r["target"][mask]
        a = np.stack([x[mask] for x in p])
        b = np.clip(a, 1.0e-15, 1 - 1.0e-15)
        groups[name] = dict(
            n=len(y),
            events=int(y.sum()),
            expected=a.sum(1).tolist(),
            loss=(-np.where(y == 1, np.log(b), np.log1p(-b))).sum(1).tolist(),
            square=np.square(a - y).sum(1).tolist(),
        )
    return dict(year=year, sites=sites, groups=groups)


def weights(t, size, reps, seed):
    """How often each of ``t`` years is drawn in each resample of circular blocks, in batches."""
    rng = np.random.default_rng([seed, size])
    for start in range(0, reps, BATCH):
        n = min(BATCH, reps - start)
        first = rng.integers(0, t, (n, (t + size - 1) // size))
        years = ((first[:, :, None] + np.arange(size)) % t).reshape(n, -1)[:, :t]
        flat = years + t * np.arange(n)[:, None]
        yield np.bincount(flat.ravel(), minlength=n * t).reshape(n, t).astype(float)


def cells(rows, endpoint):
    """Year by method arrays of one panel."""
    groups = [r["groups"][endpoint] for r in rows]
    n = np.array([g["n"] for g in groups], float)
    events = np.array([g["events"] for g in groups], float)
    expected = np.array([g["expected"] for g in groups], float)
    supported = n > 0
    norm = np.zeros_like(expected)
    norm[supported] = 10000 * np.abs(expected - events[:, None])[supported] / n[supported, None]
    return dict(
        n=n,
        events=events,
        supported=supported,
        norm=norm,
        signed=expected - events[:, None],
        loss=np.array([g["loss"] for g in groups], float),
        square=np.array([g["square"] for g in groups], float),
    )


def change(sums):
    """Percent change of every method's score against conserved on the same days."""
    return 100 * (sums / sums[..., CONSERVED : CONSERVED + 1] - 1)


def bootstrap(data, size, reps, seed, detail=False):
    """Draws of annual error, harm, pooled slow minus fast scores and, on request, panel changes.

    The same drawn years serve every panel, method and endpoint. ``harm`` is the largest percent
    change of a panel's onset score against conserved, taken again inside every resample.
    """
    t = len(next(iter(data.values()))["onset"]["n"])
    error = {e: [] for e in ENDPOINTS}
    harm = {k: [] for k, _ in SCORES}
    pooled = {k: [] for k, _ in SCORES}
    panels = {(key, e, k): [] for key in data for e in ENDPOINTS for k, _ in SCORES}
    for w in weights(t, size, reps, seed):
        for e in ENDPOINTS:
            total = 0
            for key in data:
                d = data[key][e]
                denom = w @ d["supported"].astype(float)
                if np.any(denom == 0):
                    raise ValueError("resample without support")
                total = total + (w @ d["norm"]) / denom[:, None]
            error[e].append(total / len(data))
        n = sum(w @ data[key]["onset"]["n"] for key in data)
        for k, _ in SCORES:
            sums = {key: w @ data[key]["onset"][k] for key in data}
            pooled[k].append(sum(s[:, SLOW] - s[:, FAST] for s in sums.values()) / n)
            harm[k].append(np.max([change(s) for s in sums.values()], axis=0))
            if detail:
                for key in data:
                    for e in ENDPOINTS:
                        s = sums[key] if e == "onset" else w @ data[key][e][k]
                        panels[key, e, k].append(change(s))

    def join(x):
        return {k: np.concatenate(v) for k, v in x.items() if v}

    return dict(error=join(error), harm=join(harm), pooled=join(pooled), panels=join(panels))


def upper(x, level=0.975):
    return float(np.quantile(x, level))


def interval(x):
    return np.quantile(x, [0.025, 0.975])


def points(data):
    """The numbers that do not depend on a seed."""
    out = dict(error={}, cumulative={}, pooled={}, harm={}, panels={})
    for k, _ in SCORES:
        sums = [d["onset"][k].sum(0) for d in data.values()]
        n = sum(d["onset"]["n"].sum() for d in data.values())
        out["pooled"][k] = sum(s[SLOW] - s[FAST] for s in sums) / n
        out["harm"][k] = np.max([change(s) for s in sums], axis=0)
    for key, d in data.items():
        out["panels"][key] = {}
        for e in ENDPOINTS:
            x = d[e]
            total = x["n"].sum()
            annual = x["norm"][x["supported"]]
            running = np.abs(np.cumsum(x["signed"], axis=0))[x["supported"]].mean(0)
            out["panels"][key][e] = dict(
                years=int(x["supported"].sum()),
                n=int(total),
                events=int(x["events"].sum()),
                annual=annual.mean(0),
                log_loss=x["loss"].sum(0) / total,
                brier=x["square"].sum(0) / total,
                cumulative=10000 * np.abs(x["signed"].sum(0)) / total,
                running_events=running,
                running=10000 * running / total,
                worst_year_error=annual.max(0),
            )
    for e in ENDPOINTS:
        out["error"][e] = np.mean([d[e]["norm"][d[e]["supported"]].mean(0) for d in data.values()], axis=0)
        out["cumulative"][e] = np.mean([p[e]["cumulative"] for p in out["panels"].values()], axis=0)
    return out


def rule_a(p, draws, m):
    """Annual error at least 2% below both comparators, with the 95% interval of the difference below 0."""
    checks, bounds = {}, {}
    for e in ENDPOINTS:
        r, b = p["error"][e], draws["error"][e]
        for name, i in COMPARATORS:
            diff = b[:, m] - b[:, i]
            bounds[f"{e}_vs_{name}"] = upper(diff)
            bounds[f"{e}_vs_{name}_99"] = upper(diff, 0.995)
            checks[f"a_{e}_vs_{name}_2pct"] = bool(r[m] < r[i] and r[m] <= 0.98 * r[i])
            checks[f"a_{e}_vs_{name}_interval"] = bool(bounds[f"{e}_vs_{name}"] < 0)
    return checks, bounds


def rule_d(p, m):
    """In every panel, limited harm against conserved."""
    out = {}
    for key, panel in p["panels"].items():
        for e, v in panel.items():
            for name, limit in (("annual", 1.05), ("log_loss", 1.01), ("brier", 1.01)):
                out[f"d_{key}_{e}_{name}"] = bool(v[name][m] <= limit * v[name][CONSERVED])
    return out


def rule_e(p, m):
    """Lower full-period cumulative error, averaged over panels."""
    return {
        f"e_{e}_vs_{name}": bool(p["cumulative"][e][m] < p["cumulative"][e][i])
        for e in ENDPOINTS
        for name, i in COMPARATORS
    }


def rule_b(draws):
    """Replacing fast by slow must not cost more than 5% of annual error."""
    checks, bounds = {}, {}
    for e in ENDPOINTS:
        b = draws["error"][e]
        bounds[f"b_{e}"] = upper(b[:, SLOW] - 1.05 * b[:, FAST])
        checks[f"b_{e}_within_5pct_of_fast"] = bool(bounds[f"b_{e}"] <= 0)
    return checks, bounds


def rule_c(p, draws):
    """Slow must do less harm where fast does harm."""
    checks, bounds = {}, {}
    for k, label in SCORES:
        h, b = p["harm"][k], draws["harm"][k]
        bounds[f"c_{label}"] = upper(b[:, SLOW] - b[:, FAST])
        checks[f"c_{label}_fast_harms"] = bool(h[FAST] > 0)
        checks[f"c_{label}_point_lower"] = bool(h[SLOW] < h[FAST])
        checks[f"c_{label}_interval"] = bool(bounds[f"c_{label}"] < 0)
    return checks, bounds


def seed_checks(p, data, seed, reps):
    """Both steps under one seed."""
    draws = bootstrap(data, BLOCK, reps, seed)
    a1, bounds1 = rule_a(p, draws, FAST)
    a2, bounds2 = rule_a(p, draws, SLOW)
    b, bounds_b = rule_b(draws)
    c, bounds_c = rule_c(p, draws)
    checks = dict(
        step1={**a1, **rule_d(p, FAST), **rule_e(p, FAST)},
        step2={**a2, **rule_d(p, SLOW), **rule_e(p, SLOW), **b, **c},
    )
    bounds = dict(
        a_fast=bounds1,
        a_slow=bounds2,
        **bounds_b,
        **bounds_c,
        pooled_slow_minus_fast={label: interval(draws["pooled"][k]) for k, label in SCORES},
    )
    return checks, bounds


def agree(per_seed):
    """PASS or FAIL only when every seed gives the same verdict."""
    verdicts = {all(checks.values()) for checks in per_seed}
    if len(verdicts) != 1:
        return "AMBIGUOUS"
    return "PASS" if verdicts.pop() else "FAIL"


def choose(step1, step2):
    """Step 2 counts only after step 1 passes."""
    if step1 != "PASS":
        return "do not ship"
    return "ship slow" if step2 == "PASS" else "ship fast"


def reported(p, data, reps, seed):
    """Printed beside the verdict; nothing here decides."""
    draws = bootstrap(data, BLOCK, reps, seed, detail=True)
    panels = {
        f"{key}_{e}_{label}_{name}_vs_conserved_pct": dict(
            point=p["panels"][key][e][label][i] / p["panels"][key][e][label][CONSERVED] * 100 - 100,
            interval=interval(draws["panels"][key, e, k][:, i]),
        )
        for key in data
        for e in ENDPOINTS
        for k, label in SCORES
        for name, i in CANDIDATES
    }
    # Annual error of every method, and its difference from conserved.
    error = {
        e: {
            name: dict(
                interval=interval(draws["error"][e][:, i]),
                minus_conserved=interval(draws["error"][e][:, i] - draws["error"][e][:, CONSERVED]),
            )
            for i, name in enumerate(METHODS)
        }
        for e in ENDPOINTS
    }
    sensitivity = {}  # Upper bounds of rules a, b and c with blocks of 1 and 5 years.
    for size in (1, 5):
        d = bootstrap(data, size, reps, seed)
        sensitivity[str(size)] = {
            **{
                f"{e}_{m}_minus_{name}": upper(d["error"][e][:, i] - d["error"][e][:, j])
                for e in ENDPOINTS
                for m, i in CANDIDATES
                for name, j in COMPARATORS
            },
            **{f"b_{e}": upper(d["error"][e][:, SLOW] - 1.05 * d["error"][e][:, FAST]) for e in ENDPOINTS},
            **{f"harm_{label}_slow_minus_fast": upper(d["harm"][k][:, SLOW] - d["harm"][k][:, FAST])
               for k, label in SCORES},
        }
    return dict(annual_error=error, panel_change=panels, block_sensitivity_upper=sensitivity)


def decide(runs, seeds=SEEDS, reps=REPS):
    """``runs`` maps each panel to its yearly rows from :func:`aggregate`."""
    years = [[r["year"] for r in rows] for rows in runs.values()]
    if any(y != years[0] for y in years):
        raise ValueError("panels must cover the same years")
    data = {k: {e: cells(rows, e) for e in ENDPOINTS} for k, rows in runs.items()}
    support = {f"{k}_{e}": int(data[k][e]["supported"].sum()) for k in data for e in ENDPOINTS}
    if min(support.values()) < MIN_YEARS:
        return dict(
            decision=choose("INSUFFICIENT_SUPPORT", "INSUFFICIENT_SUPPORT"),
            step1="INSUFFICIENT_SUPPORT",
            step2="INSUFFICIENT_SUPPORT",
            step2_claimed=False,
            support=support,
        )
    p = points(data)
    results = [seed_checks(p, data, seed, reps) for seed in seeds]
    per_seed = [checks for checks, _ in results]
    step = {s: agree([x[s] for x in per_seed]) for s in ("step1", "step2")}
    events = {k: v["onset"]["events"] for k, v in p["panels"].items()}
    return dict(
        decision=choose(step["step1"], step["step2"]),
        **step,
        step2_claimed=step["step1"] == "PASS",
        onset_events=events,
        sparse_panels=[k for k, n in events.items() if n < MIN_EVENTS],
        support=support,
        methods=METHODS,
        points=p,
        upper_bounds=[bounds for _, bounds in results],
        checks=per_seed,
        failed={s: sorted({k for x in per_seed for k, v in x[s].items() if not v}) for s in step},
        reported=reported(p, data, reps, seeds[0]),
    )
